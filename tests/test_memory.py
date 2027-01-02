from langgraph.store.memory import InMemoryStore

from chandra_gupta.persistence.postgres import (
    MemoryDecision,
    MemoryItem,
    delete_user_memory,
    filter_new_memories,
    format_memories_for_prompt,
    list_user_memories,
    memory_namespace,
    retrieve_user_memories,
)


def test_filter_new_memories_two_layer_dedup():
    existing = ["Uses Python daily", "Prefers concise bullet points"]

    no_write = MemoryDecision(
        should_write=False,
        memories=[MemoryItem(text="Lives in India", is_new=True)],
    )
    assert filter_new_memories(no_write, existing) == []

    mixed = MemoryDecision(
        should_write=True,
        memories=[
            MemoryItem(text="Uses Python daily", is_new=False),
            MemoryItem(text="  uses   python DAILY ", is_new=True),
            MemoryItem(text="Targets backend roles", is_new=True),
            MemoryItem(text="Targets backend roles", is_new=True),
        ],
    )
    assert filter_new_memories(mixed, existing) == ["Targets backend roles"]


def test_store_user_isolation_and_prompt_formatting():
    store = InMemoryStore()
    store.put(memory_namespace("alice"), "m1", {"data": "Codes in Python"})
    store.put(memory_namespace("bob"), "m2", {"data": "Codes in Go"})

    alice_mems = retrieve_user_memories(store, "alice")
    bob_mems = retrieve_user_memories(store, "bob")
    assert alice_mems == ["Codes in Python"]
    assert bob_mems == ["Codes in Go"]

    block = format_memories_for_prompt(alice_mems)
    assert "Codes in Python" in block
    assert "Codes in Go" not in block

    delete_user_memory(store, "alice", "m1")
    assert list_user_memories(store, "alice") == []
    assert len(list_user_memories(store, "bob")) == 1
