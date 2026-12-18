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


def audit(model, game, sheet):
    return {**checks(game, sheet), "without_one": remove_one(model, game["deck"])}
