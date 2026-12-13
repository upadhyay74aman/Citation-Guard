import unittest

from citationguard.verify.agent import agent_verify


class FakeStore:
    def search(self, query, paper, k=10):
        return [{"text": f"evidence for {query}", "page": 1,
                 "section": "1", "paper": paper}]


class FakeJudge:
    def best_evidence(self, claim, chunks):
        # Keep every atomic claim in the uncertain band so the test checks
        # that the router is called per subclaim, not once for the raw claim.
        chunk = chunks[0]
        return {
            "score": 0.40,
            "contradiction": 0.0,
            "verdict": "partially",
            "evidence_page": chunk["page"],
            "evidence_section": chunk["section"],
            "evidence_text": chunk["text"],
        }


class FakeRouter:
    def __init__(self):
        self.calls = []

    def rewrite_query(self, claim, weak_evidence):
        self.calls.append(claim)
        return claim + " retry"


class AgentDecompositionTest(unittest.TestCase):
    def test_compound_claim_is_verified_as_atomic_subclaims(self):
        router = FakeRouter()
        claim = {
            "claim_id": "test-1",
            "paper": "rag",
            "gold": "partially",
            "corruption": "",
            "text": "The retriever is DPR-based and the generator is BART-large.",
        }

        result = agent_verify(FakeStore(), FakeJudge(), router, claim)

        self.assertEqual(len(result["subclaims"]), 2)
        self.assertEqual(len(router.calls), 4)  # 2 atomic claims × 2 steps
        self.assertEqual(result["verdict"], "partially")
        self.assertEqual(result["agent_steps"], 4)


if __name__ == "__main__":
    unittest.main()
