import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
CHAIN_ROUND = ["passage_id", "schedule", "round"]
CHECKPOINTS = [1, 8, 16]
SINGLE = ["qwen_only", "smollm_only"]
ALTERNATING = ["alternate_qwen_first", "alternate_smollm_first"]


def load_claims(run_dir, scores):
    key = pd.read_csv(run_dir / "annotation_key.csv")
    labels = pd.read_csv(run_dir / "annotations.csv", keep_default_na=False, encoding="utf-8-sig")
    claims = key.merge(labels, on="annotation_id", how="outer", validate="one_to_one")
    claims["label"] = claims["label"].str.strip().str.lower()
    if not claims["label"].isin(["preserved", "missing", "contradicted"]).all():
        raise ValueError("Complete the human labels using preserved, missing, or contradicted")
    claims = claims.merge(
        scores[CHAIN_ROUND + ["group", "retention_checkpoint"]],
        on=CHAIN_ROUND, how="left", validate="many_to_one",
    )
    expected = scores.loc[
        scores["retention_checkpoint"] | scores["round"].eq(16), CHAIN_ROUND
    ].set_index(CHAIN_ROUND).index
    counts = claims.groupby(CHAIN_ROUND)["claim_id"].agg(["size", "nunique"])
    if set(counts.index) != set(expected) or not counts.eq(4).all().all():
        raise ValueError("The report requires four labeled claims for each planned checkpoint rewrite")
    return claims.assign(preserved=claims["label"].eq("preserved"))


def paired_results(final):
    metrics = ["similarity", "length_ratio", "retention"]
    single = final[final["schedule"].isin(SINGLE)].groupby("passage_id")[metrics].mean()
    alternating = final[final["schedule"].isin(ALTERNATING)].groupby("passage_id")[metrics].mean()
    gaps = alternating - single
    draws = np.random.default_rng(0).choice(gaps["retention"].to_numpy(), size=(20_000, len(gaps)))
    interval = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    comparison = pd.DataFrame({
        "single_model_mean": single.mean(),
        "alternating_mean": alternating.mean(),
        "alternating_minus_single": gaps.mean(),
        "n_lower_under_alternation": gaps.lt(0).sum(),
        "n_tied": gaps.eq(0).sum(),
        "n_higher_under_alternation": gaps.gt(0).sum(),
    })
    return gaps, comparison, interval


def plot_report(curves, checkpoints, gaps, output):
    fig, (similarity, length) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for label, curve in curves.groupby("schedule_label", sort=False):
        similarity.plot(curve["round"], curve["similarity"], label=label)
        length.plot(curve["round"], curve["length_ratio"])
    similarity.set(ylabel="Mean cosine similarity")
    length.set(ylabel="Length (% of original)")
    length.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in (similarity, length):
        ax.set(xlabel="Rewrite round", xticks=range(0, 17, 4))
    similarity.legend(frameon=False)
    fig.savefig(output / "figure_1_similarity_and_length.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 3), layout="constrained")
    ax.plot(checkpoints.index, checkpoints["retention"], marker="o")
    for round_number, row in checkpoints.iterrows():
        ax.annotate(f"{int(row.preserved)}/{int(row.total)}", (round_number, row.retention),
                    xytext=(0, 6), textcoords="offset points", ha="center")
    ax.set(xlabel="Rewrite round", ylabel="Claims preserved", xticks=CHECKPOINTS, ylim=(0, 1.08))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(output / "figure_2_checkpoint_retention.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 3), layout="constrained")
    ax.axhline(0, color="0.7", linewidth=1)
    ax.axvline(0, color="0.7", linewidth=1)
    ax.scatter(gaps["similarity"], 100 * gaps["retention"], alpha=0.7)
    ax.set(xlabel="Similarity difference", ylabel="Retention difference (percentage points)")
    fig.savefig(output / "figure_3_paired_differences.png", dpi=160)
    plt.close(fig)


def build_report(run_dir, output):
    scores = pd.read_csv(run_dir / "scores.csv")
    expected = pd.MultiIndex.from_product(
        [scores["passage_id"].unique(), SINGLE + ALTERNATING, range(17)], names=CHAIN_ROUND
    )
    actual = scores.set_index(CHAIN_ROUND).index
    if (len(expected) != 24 * 4 * 17 or not actual.is_unique or set(actual) != set(expected)
            or not scores[["similarity", "length_ratio"]].notna().all().all()):
        raise ValueError("The report requires scores for all 24 passages, four schedules, and rounds 0–16")

    claims = load_claims(run_dir, scores)
    curves = scores.groupby(["schedule_label", "round"], sort=False)[["similarity", "length_ratio"]].mean()
    curves = curves.sort_index(level="round", sort_remaining=False).reset_index()
    pooled = scores.groupby("round").agg(
        similarity=("similarity", "mean"), length_ratio=("length_ratio", "mean"),
        exact_repeats=("unchanged", lambda values: values.eq(True).sum()),
    )

    final_claims = claims[claims["round"].eq(16)]
    final = scores[scores["round"].eq(16)].join(
        final_claims.groupby(CHAIN_ROUND)["preserved"].mean().rename("retention"), on=CHAIN_ROUND
    )
    final_table = final.groupby("schedule", sort=False).agg(
        similarity=("similarity", "mean"), length_ratio=("length_ratio", "mean")
    ).join(final_claims.groupby("schedule")["preserved"].agg(preserved="sum", total="size"))
    final_table["retention"] = final_table["preserved"] / final_table["total"]

    checkpoints = claims[claims["retention_checkpoint"]].groupby("round")["preserved"].agg(
        preserved="sum", total="size"
    )
    checkpoints["retention"] = checkpoints["preserved"] / checkpoints["total"]
    genre = claims.assign(failed=~claims["preserved"]).groupby("group")["failed"].agg(
        failed="sum", total="size"
    )
    genre["failure_rate"] = genre["failed"] / genre["total"]
    gaps, comparison, interval = paired_results(final)

    example = final_claims.query("passage_id == 'main-24' and schedule == 'alternate_smollm_first'")
    example = example.join(
        final.set_index(CHAIN_ROUND)["similarity"], on=CHAIN_ROUND
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("round_summary", pooled), ("schedule_round_summary", curves.set_index(["schedule_label", "round"])),
        ("final_by_schedule", final_table), ("checkpoint_retention", checkpoints),
        ("claim_failures_by_genre", genre), ("paired_differences", gaps), ("paired_summary", comparison),
    ):
        table.to_csv(output / f"{name}.csv")
    example[["claim", "label", "notes", "rewrite", "similarity"]].to_csv(output / "main_24_example.csv", index=False)
    summary = {
        "rewrites": int(scores["round"].gt(0).sum()),
        "exact_repeats": int(pooled["exact_repeats"].sum()),
        "claim_labels": claims["label"].value_counts().to_dict(),
        "retention_difference_bootstrap_95_ci": interval.tolist(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_report(curves, checkpoints, gaps, output)


def main():
    parser = argparse.ArgumentParser(description="Rebuild the study figures and tables from saved data.")
    parser.add_argument("run_dir", nargs="?", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--output", type=Path, default=ROOT / "report")
    args = parser.parse_args()
    if args.output.resolve() == args.run_dir.resolve():
        parser.error("Choose an output directory separate from the saved run")
    try:
        build_report(args.run_dir, args.output)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote report tables and figures to {args.output}")


if __name__ == "__main__":
    main()
