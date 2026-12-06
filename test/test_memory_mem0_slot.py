"""The Mem0 slot must refuse honestly.

The requirement was to verify Mem0 before adopting it. This suite pins the verdict:
the adapter exists for a future semantic backend, and selecting it for procedural
memory fails loudly rather than silently pulling an embedding provider into a
clinical framework.
"""

from __future__ import annotations

import pytest

from memory.adapters.mem0_adapter import LIMITATION, Mem0Adapter
from memory.composition import build_provider
from memory.errors import MemoryUnavailableError
from memory.models import Procedure, ProcedureQuery, ProcedureStatus, ProcedureStep


def _procedure() -> Procedure:
    return Procedure(
        procedure_id="p-1",
        name="allergy-workflow",
        agent_id="ehr",
        task_type="allergy-lookup",
        status=ProcedureStatus.DRAFT,
        steps=(ProcedureStep(0, "Do the thing"),),
    )


class TestCompositionRefusal:
    def _config(self, provider: str):
        from types import SimpleNamespace

        memory = SimpleNamespace(
            enabled=True, provider=provider, path=":memory:", agents={}
        )
        return SimpleNamespace(knowledge=SimpleNamespace(memory=memory))

    def test_selecting_mem0_names_the_limitation(self):
        with pytest.raises(ValueError) as exc:
            build_provider(self._config("mem0"))

        message = str(exc.value)
        assert "embedder" in message
        assert "structured" in message

    def test_an_unknown_provider_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown memory provider"):
            build_provider(self._config("pinecone"))

    def test_the_structured_provider_builds(self):
        provider = build_provider(self._config("structured"))

        assert provider.count() == 0
        provider.close()


class TestAdapter:
    def test_without_a_backend_every_operation_explains_why(self):
        adapter = Mem0Adapter()

        assert adapter.available is False
        with pytest.raises(MemoryUnavailableError, match="embedder"):
            adapter.add(_procedure())

    def test_the_limitation_is_specific_and_actionable(self):
        assert "vector store" in LIMITATION
        assert "infer=False" in LIMITATION
        assert "provider='structured'" in LIMITATION

    def test_it_conforms_to_the_provider_protocol(self):
        from memory.provider import MemoryProvider

        assert isinstance(Mem0Adapter(), MemoryProvider)

    def test_a_supplied_backend_still_refuses_procedures(self):
        """Even wired up, Mem0 is the wrong shape for a procedure."""

        class _FakeMem0:
            def add(self, *args, **kwargs):
                raise AssertionError("must not be called for a procedure")

        adapter = Mem0Adapter(_FakeMem0())

        assert adapter.available is True
        with pytest.raises(MemoryUnavailableError, match="structured"):
            adapter.add(_procedure())

    def test_lookup_refuses_similarity_retrieval(self):
        adapter = Mem0Adapter(object())

        with pytest.raises(MemoryUnavailableError, match="similarity|score"):
            adapter.lookup(ProcedureQuery(agent_id="ehr"))

    def test_approval_has_no_mem0_equivalent(self):
        with pytest.raises(MemoryUnavailableError, match="approval"):
            Mem0Adapter(object()).approve("p-1", "me")

    def test_names_is_empty_not_an_error(self):
        assert Mem0Adapter().names() == []
