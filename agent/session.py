from datetime import datetime
import json
import uuid
from contextlib import asynccontextmanager
from client.llm_client import LLMClient
from client.model_router import ModelRouter
from config.config import Config
from config.loader import get_data_dir
from context.compaction import ChatCompactor
from context.loop_detector import LoopDetector
from context.manager import ContextManager
from hooks.hook_system import HookSystem
from registries.model_registry import ModelRegistry
from safety.approval import ApprovalManager
from tools.mcp.mcp_manager import MCPManager
from tools.discovery import ToolDiscoveryManager
from tools.registry import create_default_registry
from utils.mlflow_tracker import get_mlflow_tracker
from utils import mlflow_tracker as mlflow_tracking
from utils.logging_config import get_logger, prompts_enabled
from typing import List, Dict, Any, Optional
import asyncio
import mlflow

logger = get_logger(__name__)


class Session:
    def __init__(self, config: Config):

        self.config = config
        # Model selection layer: registry resolves logical names to LiteLLM
        # model strings; router picks a logical model per request. Both are
        # consumed by the LLMClient — agents never touch LiteLLM directly.
        self.model_registry = ModelRegistry(config.models.definitions)
        self.model_router = ModelRouter()
        self.client = LLMClient(
            config=config,
            model_registry=self.model_registry,
            model_router=self.model_router,
        )
        self.tool_registry = create_default_registry(config=config)
        self.context_manager: ContextManager | None = None
        self.discovery_manager = ToolDiscoveryManager(
            self.config,
            self.tool_registry,
        )
        self.mcp_manager = MCPManager(self.config)
        self.chat_compactor = ChatCompactor(self.client)
      
        self.pending_approvals = {}
        self.event_queue: asyncio.Queue = asyncio.Queue()
        self.approval_manager = ApprovalManager(
            self.config.approval,
            self.config.cwd,
            confirmation_callback=self._request_user_confirmation,
        )

        # Add global MLflow tracker
        self.mlflow_tracker = get_mlflow_tracker(self.config)
        # One run per execution, started by start_mlflow_run(). A session is not
        # an execution, so nothing is created here — starting a run at init
        # produced a second, empty run per session and terminated runs this
        # session did not own.
        self.mlflow_run = None
        # Correlation id shared with evaluation, so scores, the trace and the
        # token usage are all found together. Assigned when the execution starts.
        self.execution_id: str | None = None
        self.loop_detector = LoopDetector()
        self.hook_system = HookSystem(self.config)
        self.session_id = str(uuid.uuid4())
        self.created_at = datetime.now()
        self.updated_at = datetime.now()
        self.turn_count = 0
        self.agent_name = None
        self.auth_token: str | None = None

        self.metadata: dict[str, any] = {}

    async def _request_user_confirmation(self, confirmation):

        logger.debug(
            "Tool confirmation requested",
            extra={"fields": {"tool": confirmation.tool_name}},
        )
        approval_id = str(uuid.uuid4())

        future = asyncio.get_running_loop().create_future()

        self.pending_approvals[approval_id] = future
        logger.debug("Awaiting approval decision", extra={"fields": {"approval_id": approval_id}})

        # send approval event to frontend
        await self.event_queue.put({
            "type": "approval_request",
            "data": {
                "approval_id": approval_id,
                "tool_name": confirmation.tool_name,
                "description": confirmation.description,
                "params": confirmation.params
            }
        })

        try:
            # Code stops here until the /approve route calls future.set_result()
            approved = await future
            logger.debug(
                "Approval decision received",
                extra={"fields": {"approval_id": approval_id, "approved": approved}},
            )
            return approved
        finally:
            # Ensure we ALWAYS clean up the dictionary, even if there's an error
            if approval_id in self.pending_approvals:
                del self.pending_approvals[approval_id]

    async def handle_approval(self, approval_id: str, approved: bool) -> bool:
        """
        This is the 'Resolver'. It is called by the WebSocket or API 
        when the user actually clicks 'Approve' or 'Deny'.
        """
        if approval_id in self.pending_approvals:
            future = self.pending_approvals[approval_id]
            if not future.done():
                # This 'wakes up' the _request_user_confirmation method above
                future.set_result(approved)
                return True
        
        logger.warning(
            "No pending approval found for id %s", approval_id
        )
        return False
    
    @property
    def turn_count(self) -> int:
        return getattr(self, '_turn_count', 0)
    
    @turn_count.setter
    def turn_count(self, value: int) -> None:
        self._turn_count = value

    async def initialize(self, *, enable_mcp: bool | None = None) -> None:
        
        if self.context_manager:
            return

        should_init_mcp = (
            bool(self.metadata.get("enable_mcp", True))
            if enable_mcp is None
            else enable_mcp
        )
        if should_init_mcp:
            await self.mcp_manager.initialize(auth_token=self.auth_token)
            self.mcp_manager.register_tools(self.tool_registry)

        self.discovery_manager.discover_all()
        self.context_manager = ContextManager(
            config=self.config,
            user_memory=self._load_memory(),
            tools=self.tool_registry.get_tools(),
        )

        logger.info(
            "Session initialized",
            extra={
                "fields": {
                    "session_id": self.session_id,
                    "tools": len(self.tool_registry.get_tools()),
                }
            },
        )

        # End-of-execution metrics: one run per execution, started by
        # start_mlflow_run(). Nothing is created here — a session is not an
        # execution, and starting a run at init produced a second, empty run
        # per session while terminating runs this session did not own.

    def set_tools(self, tools: list) -> None:
        """Restrict the tools available in this session.

        Accepts Tool instances or plain tool names and applies them through
        the existing ToolRegistry's ``allowed_tools`` filter, so the tool
        registry itself is untouched.

        Args:
            tools: Tool instances or tool names to allow.
        """
        self.config.allowed_tools = [getattr(tool, "name", tool) for tool in tools]

    def route_model(self, messages: list[dict[str, Any]] | None) -> str | None:
        """Return the logical model to use for a request, if routing is on.

        Args:
            messages: Chat messages used by the router to classify the
                request.

        Returns:
            A logical model name, or None to use the configured default.
        """
        if not self.config.llm_routing_enabled:
            return None
        return self.model_router.route(messages=messages)

    def _load_memory(self, agent_id: str | None = None) -> str | None:
        """Return this user's stored notes, as a prompt fragment.

        Scoped. Previously this read one global ``user_memory.json`` and injected
        it into every agent's prompt for every user — one user's notes reaching
        another user's context, in a framework that handles patient data.

        When an ``agent_id`` is provided (either directly or via
        ``session.metadata["memory_agent_id"]``), retrieval is restricted to
        that exact ``(user_id, agent_id)`` scope and fails closed when
        ``user_id`` is missing (never falling back to ``"anonymous"`` or ``"*"``).

        A user-scoped read only: procedures are handled by ``memory.manager``.
        """
        try:
            from memory.adapters.sqlite_user_memory import ScopedUserMemory

            raw_user_id = self.metadata.get("user_id")
            user_id = raw_user_id.strip() if isinstance(raw_user_id, str) else raw_user_id
            effective_agent_id = (
                agent_id if agent_id is not None else self.metadata.get("memory_agent_id")
            )
            if effective_agent_id is not None and not user_id:
                return None

            store = ScopedUserMemory(get_data_dir() / "user_memory")
            return store.render(user_id, agent_id=effective_agent_id)
        except Exception as exc:  # noqa: BLE001 - memory must never break a turn
            logger.debug("User memory unavailable: %s", exc)
            return None

    def increment_turn(self) -> int:
        self.turn_count += 1
        self.updated_at = datetime.now()

        return self.turn_count

    def get_stats(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "turn_count": self.turn_count,
            "message_count": self.context_manager.message_count,
            "token_usage": self.context_manager.total_usage,
            "tools_count": len(self.tool_registry.get_tools()),
            "mcp_servers": len(self.tool_registry.connected_mcp_servers),
            # "mlflow_stats": self.mlflow_tracker.get_session_stats()
        }

        

    @asynccontextmanager
    async def trace_agent_run(self, user_message: str):

        if self.mlflow_tracker:
            with self.mlflow_tracker.start_span(
                name="agent_run",
                attributes={
                    "span_type": "agent",
                    "session_id": self.session_id,
                    "user_message": user_message[:200],
                },
            ):
                yield
        else:
            yield

    def start_mlflow_run(self, message: str):
        """Start the single run representing this execution.

        Owns the whole lifecycle: mints the ``execution_id`` that evaluation also
        uses, starts one run, and tags it with the correlation ids. Safe when
        tracking is off — the run is simply None.

        Args:
            message: The user's input for this execution. Only its length is
                tagged unless ``LOG_PROMPTS`` is on, so patient text does not
                reach MLflow tags.
        """
        if not self.mlflow_tracker:
            self.mlflow_run = None
            return

        # A fresh id per execution, not per session. One session serves many
        # turns and each turn is its own execution; reusing a single id made
        # every turn after the first look like a duplicate to the evaluator.
        self.execution_id = str(uuid.uuid4())

        try:
            self.mlflow_run = mlflow_tracking.begin_execution(
                self.mlflow_tracker,
                agent_name=self.agent_name or "unknown",
                session_id=self.session_id,
                execution_id=self.execution_id,
            )

            if self.mlflow_run is not None:
                if prompts_enabled():
                    self.mlflow_tracker.set_tag("user_message", message[:200])
                else:
                    self.mlflow_tracker.set_tag("user_message_chars", str(len(message)))

        except Exception as e:
            logger.warning("Failed to start MLflow run: %s", e)
            self.mlflow_run = None


    def end_mlflow_run(self):

        if self.mlflow_tracker and self.mlflow_run:
            mlflow_tracking.end_execution(self.mlflow_tracker)
            self.mlflow_run = None

    def cleanup(self):
        """Cleanup session resources."""
        self.end_mlflow_run()

    def reset(self):
        if self.context_manager:
            self.context_manager.clear() 
            # self.context_manager.set_system_prompt(None)   # or reset()
            self.turn_count = 0
