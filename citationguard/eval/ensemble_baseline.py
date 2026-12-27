"""Run the original no-retry pipeline on the ensemble holdout."""
from citationguard.eval.cohorts import samples
from citationguard.eval.ensemble import save
from citationguard.verify.judge import Judge
from citationguard.verify.pipeline import verify_claim


def main():
    judge = Judge(review=True)
    output = []
    for row, store in samples("test"):
        claim = dict(claim_id=row["prompt"], paper=row["doc"], gold="unknown",
                     corruption="", text=row["claim"])
        result = verify_claim(store, judge, claim, "no_retry")
        output.append([row["doc"], row["prompt"], row["direction"], result["verdict"]])
        if len(output) % 15 == 0:
            print("Baseline", len(output))
    save("baseline", output)


if __name__ == "__main__":
    main()
