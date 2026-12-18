"""Read-only challenges to a frozen receipt. Never consulted by the optimizer."""


def checks(game, sheet):
    # Matching types is weaker than matching causal effects or instance IDs.
    played = [
        {a[2] for _, (_, _, _, a) in f["events"] if a[0] == "play"}
        for f in game.get("bosses", {}).values()
    ]
    profiles = {}
    for key, p in sheet["profiles"].items():
        anchor = p["anchor"]
        meets = [anchor in group for group in played]
        together = [
            seen
            and all(group.intersection(options) for options in p["partners"].values())
            for seen, group in zip(meets, played, strict=True)
        ]
        profiles[key] = {"anchor_fights": sum(meets), "all_roles_fights": sum(together)}
    top = profiles.get(sheet["strongest"])
    warnings = []
    if sheet["strongest"] is None:
        warnings.append("no_complete_profile")
    if not played:
        warnings.append("no_boss_log")
    elif top is not None:
        if not top["anchor_fights"]:
            warnings.append("strongest_anchor_not_played")
        elif not top["all_roles_fights"]:
            warnings.append("partners_not_played_together")
    if (
        sheet["build"] >= 0.7
        and sheet.get("combat") is not None
        and sheet["combat"] < 0.3
    ):
        warnings.append("high_build_low_execution")
    return {"profiles": profiles, "warnings": warnings}


def remove_one(model, pile):
    """Structural ablation only. Never replay old actions against the edited pile."""
    out = []
    for i, card in enumerate(pile):
        if card in pile[:i]:
            continue
        other = pile[:i] + pile[i + 1 :]
        reduced = model.build(other) if other else {"build": 0.0, "strongest": None}
        out.append(
            {
                "removed": card,
                "copies": pile.count(card),
                "build": reduced["build"],
                "strongest": reduced["strongest"],
            }
        )
    return out


def reuse_only(sheet):
    """Untrained audit alternative. No marginal credit for unused extra copies."""

    def support(m):
        return sum(
            min(2, len({p["result_play"] for p in fight})) / 2 for fight in m["proofs"]
        ) / len(m["proofs"])

    return max(
        (support(m) for m in sheet["matches"] if m["potential"] and m["proofs"]),
        default=0.0,
    )


def audit(model, game, sheet):
    out = {**checks(game, sheet), "without_one": remove_one(model, game["deck"])}
    if sheet.get("version") == "JoyRM/2" and sheet.get("realized") is not None:
        out["reuse_only_diagnostic"] = reuse_only(sheet)
    return out
