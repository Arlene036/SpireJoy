"""Remove a shared action-kind offset only inside the Build comparison loss."""

from collections import defaultdict

import torch


def contextual_rows(rows):
    """Project out uniform shifts per kind using all rank menus for one role.

    Every menu contributes one mean per legal kind. Work across forward-pass
    chunks, never across roles, PPO batches, or epochs. A singleton and a
    one-kind group have no between-menu contrast and retain the original loss.
    """
    groups = defaultdict(list)
    legal = []
    for index, (row, z, ref) in enumerate(rows):
        kinds = tuple(map(int, row["cls_kind"]))
        n = len(kinds)
        if (
            n < 2
            or z.ndim != 1
            or z.shape != ref.shape
            or n > len(z)
            or not torch.isfinite(z[:n]).all()
            or not torch.isfinite(ref[:n]).all()
            or torch.isfinite(z[n:]).any()
            or torch.isfinite(ref[n:]).any()
        ):
            raise ValueError("invalid ranking support")
        # Ignore padding before subtraction, so -inf - -inf cannot occur.
        legal.append((row, z[:n], ref[:n].detach()))
        signature = tuple(sorted(set(kinds)))
        groups[signature].append((index, kinds))

    result = legal.copy()
    count = 0
    for signature, group in groups.items():
        if len(signature) < 2 or len(group) < 2:
            continue
        means = []
        for i, kinds in group:
            _, z, ref = legal[i]
            delta = z - ref
            means.append(
                torch.stack(
                    [
                        delta[[j for j, t in enumerate(kinds) if t == k]].mean()
                        for k in signature
                    ]
                )
            )
        common = torch.stack(means).mean(0)
        offsets = common - common.mean()
        for i, kinds in group:
            row, z, ref = legal[i]
            result[i] = (row, z - offsets[[signature.index(k) for k in kinds]], ref)
        count += len(group)
    return result, count
