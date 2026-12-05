"""Check campaign identity, complete coverage, source hashes, and saved instruments."""

import hashlib
import itertools
import json
import zipfile

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def read(path):
    return json.loads(path.read_bytes())


def check_campaign(root, run, kind):
    campaign = read(run / "campaign.json")
    key, spec = campaign["key"], campaign["identity"]
    assert canonical(spec) == key
    for filename in ("status.json", "summary.json"):
        data = read(run / filename)
        assert data["campaign"] == key and not data["incomplete"]
        assert data.get("status") == "complete" or data.get("complete") is True
    assert spec["start_row"] == spec["end_row"] == kind
    source = "qip-hard-code-v2441.zip" if kind == "hard_points" else "qip-noise-code-v2441.zip"
    with zipfile.ZipFile(root / "source" / source) as z:
        for path, expected in spec["source"].items():
            assert digest(z.read(path)) == expected, path
    results = {}
    units = run / "units"
    for path in sorted(units.glob("*.json")):
        record = read(path)
        payload = record["payload"]
        assert record["campaign"] == key and record["job"] == {"name": path.stem}
        assert record["sha256"] == canonical(payload)
        if "artifact" in payload:
            assert payload["artifact"] == path.with_suffix(".npz").name
            assert payload["artifact_sha256"] == digest(path.with_suffix(".npz").read_bytes())
        results[path.stem] = payload["result"]
    if kind == "hard_points":
        points = read(root / "frontier-v2.4.41/hard_points.json")["points"]
        names = {"hard-" + p["label"] for p in points}
        assert len(names) == 56 and {p.stem for p in units.glob("*.npz")} == names
        assert set(results) == names | {"hard-control", "hard-tune-4", "hard-tune-5", "hard-tune-6"}
        preserved = 0
        with zipfile.ZipFile(root / "source/recovered-hard-origin.zip") as z:
            original = json.loads(z.read("campaign.json"))["key"]
            for path in units.glob("*.json"):
                record = read(path)
                if "origin_campaign" not in record:
                    continue
                assert record["origin_campaign"] == original
                prior = json.loads(z.read("units/" + path.name))
                assert record["payload"] == prior["payload"]
                if path.with_suffix(".npz").exists():
                    assert path.with_suffix(".npz").read_bytes() == z.read("units/" + path.stem + ".npz")
                    preserved += 1
        assert preserved == 15
        return {"checked_instruments": len(names), "preserved": preserved, "new": 56 - preserved}

    axes = spec["noise_axes"]
    expected = list(itertools.product(*axes.values()))
    rows = []
    for name, batch in results.items():
        if not name.startswith("noise-grid-"):
            continue
        assert batch["starts"] == 64 and batch["steps"] == 400
        with np.load(units / (name + ".npz"), allow_pickle=False) as data:
            for field in ("u1", "u2", "u3"):
                u = data[field]
                assert np.max(np.abs(u.conj().swapaxes(-2, -1) @ u - np.eye(4))) < 1e-11
            for pt, noise in zip(batch["rows"], data["noise"], strict=True):
                e, wait, ratio, depol = expected[len(rows)]
                assert tuple(pt[k] for k in axes) == (e, wait, ratio, depol)
                assert list(noise) == [2*e, e, wait, ratio, depol]
                law = np.array(pt["law"]).reshape(2, 16)
                assert law.min() > -1e-12 and np.allclose(law.sum(axis=1), 1, atol=1e-12, rtol=0)
                assert abs(law.max(axis=0).sum()/2 - pt["success"]) < 1e-12
                rows.append(pt)
    assert len(rows) == len(expected) == 1080
    assert sum(p["success"] > .626305 for p in rows) == 610
    assert sum(p["fixed_receiver_success"] > .626305 for p in rows) == 364
    return {"checked_noise_settings": len(rows), "fixed_above": 364, "optimized_above": 610}
