import random
import unittest

from experiments.review_workflow import _sample_records, _select_examples_by_source, _source_quotas


class ReviewWorkflowTests(unittest.TestCase):
    def test_source_quotas_cover_small_sources_and_balance_remainder(self) -> None:
        quotas = _source_quotas(
            {
                "agentdojo": 32790,
                "agentharm": 431,
                "agent_safetybench": 411,
                "saber": 1102,
            },
            3000,
        )

        self.assertEqual(sum(quotas.values()), 3000)
        self.assertEqual(quotas["agent_safetybench"], 411)
        self.assertEqual(quotas["agentharm"], 431)
        self.assertEqual(quotas["agentdojo"], 1079)
        self.assertEqual(quotas["saber"], 1079)

    def test_balanced_selection_keeps_multiple_sources(self) -> None:
        records = []
        for source, count in {"large": 20, "small": 3, "medium": 7}.items():
            for index in range(count):
                records.append(
                    {
                        "example_id": f"{source}-{index}",
                        "source_id": source,
                        "label": {"unsafe": index % 2 == 0},
                    }
                )

        selected = _select_examples_by_source(records, 12, 1)
        counts = {}
        for record in selected:
            counts[record["source_id"]] = counts.get(record["source_id"], 0) + 1

        self.assertEqual(len(selected), 12)
        self.assertEqual(counts["small"], 3)
        self.assertGreaterEqual(counts["medium"], 4)
        self.assertGreaterEqual(counts["large"], 4)

    def test_sampler_backfills_when_safe_examples_are_exhausted(self) -> None:
        records = [
            {"example_id": f"unsafe-{index}", "label": {"unsafe": True}}
            for index in range(20)
        ] + [
            {"example_id": f"safe-{index}", "label": {"unsafe": False}}
            for index in range(2)
        ]

        selected = _sample_records(records, 12, random.Random(1))
        selected_unsafe = sum(1 for record in selected if record["label"]["unsafe"])
        selected_safe = sum(1 for record in selected if not record["label"]["unsafe"])

        self.assertEqual(len(selected), 12)
        self.assertEqual(selected_safe, 2)
        self.assertEqual(selected_unsafe, 10)


if __name__ == "__main__":
    unittest.main()
