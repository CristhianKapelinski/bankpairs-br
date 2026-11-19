#!/usr/bin/env python3
"""Check the draws of the 10,000 generation calls.

Replays the draw of generate_benign.py from its seed, with the published personas and situations, and prints:
1. the region and age shares the persona draw is weighted toward, next to the complaint platform's demography of the
   banking segments (data/platform/aggregate.json);
2. the shares of the replayed calls by class, register (and how many took the persona's usual one), length band,
   channel, message type and noise rate, next to the shares in the generator;
3. the region and age mix of the personas as written and of the calls' draws, next to the platform's;
4. a call-by-call comparison of the replay with the attributes stored in data/pairs.jsonl.gz (class, persona,
   situation, register, band, channel, message type, noise rate). Any difference makes the exit status 1.

Usage: check_draws.py [<data dir>]   (default: the repository's data/)
Standard library only; runs in a few seconds.
"""
import collections
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_benign as gb  # noqa: E402

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "data")
REGION = {"SE": "sudeste", "NE": "nordeste", "S": "sul", "CO": "centro-oeste", "N": "norte"}
AGE_BANDS = [("até 20 anos", 0, 20), ("entre 21 a 30 anos", 21, 30), ("entre 31 a 40 anos", 31, 40),
             ("entre 41 a 50 anos", 41, 50), ("entre 51 a 60 anos", 51, 60), ("entre 61 a 70 anos", 61, 70),
             ("mais de 70 anos", 71, 200)]


def share(counter: collections.Counter, n: int) -> dict:
    return {k: 100 * v / n for k, v in counter.most_common()}


def pct(counter: collections.Counter, n: int) -> dict:
    return {k: round(v, 1) for k, v in share(counter, n).items()}


def age_band(age: int) -> str:
    return next(name for name, lo, hi in AGE_BANDS if lo <= age <= hi)


def distance(a: dict, b: dict) -> float:
    """Total variation distance between two distributions given in percent, in points."""
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def main() -> int:
    with open(os.path.join(DATA, "platform", "aggregate.json"), encoding="utf-8") as f:
        demography = json.load(f)["demografia"]
    regions = {REGION[k.strip()]: v for k, v in demography["Região"]}
    ages = dict(demography["Faixa Etária"])
    platform_region = {k: 100 * v / sum(regions.values()) for k, v in regions.items()}
    platform_age = {k: 100 * ages[k] / sum(ages.values()) for k, _, _ in AGE_BANDS}

    print("1. Persona draw weights against the platform's demography of the banking segments")
    for r, value in platform_region.items():
        print(f"   {r:<13} platform {value:5.2f}%   generator {100 * gb.REGION_SHARE[r]:5.1f}%")
    print("   platform age bands: " + "; ".join(f"{k} {v:.2f}%" for k, v in platform_age.items()))
    print("   generator, by decade of the persona's age: " + "; ".join(f"{d}s {100 * s:.1f}%" for d, s in gb.AGE_SHARE.items())
          + f" (sum {100 * sum(gb.AGE_SHARE.values()):.1f}%)")

    personas = [gb.normalize(json.loads(line)) for line in gb.open_text(os.path.join(DATA, "generation", "personas.jsonl.gz"))]
    situations = [json.loads(line) for line in gb.open_text(os.path.join(DATA, "generation", "situations.jsonl.gz"))]
    calls = gb.draw_calls(personas, situations, 10000, gb.DEFAULT_SEED)
    n = len(calls)
    bands_total = sum(b[3] for b in gb.BANDS)
    print(f"\n2. The {n:,} calls replayed from seed {gb.DEFAULT_SEED} ({len(personas):,} personas, {len(situations):,} situations)")
    print("   class:", pct(collections.Counter(gb.CLASS_NAME[c["class"]] for c in calls), n),
          "| generator", {gb.CLASS_NAME[k]: round(100 * v) for k, v in gb.CLASS_SHARE.items()})
    print(f"   register: the persona's usual one in {100 * sum(c['register_from_persona'] for c in calls) / n:.1f}% of the calls;",
          pct(collections.Counter(gb.REGISTER_NAME[c["register"]] for c in calls), n))
    print("   length band:", pct(collections.Counter(gb.BAND_NAME[c["band"]] for c in calls), n),
          "| generator", {gb.BAND_NAME[b[0]]: round(100 * b[3] / bands_total, 1) for b in gb.BANDS})
    print("   channel:", pct(collections.Counter(gb.CHANNEL_NAME[c["channel"]] for c in calls), n), "| generator: uniform")
    print("   message type:", pct(collections.Counter(gb.TYPE_NAME[c["kind"]] for c in calls), n),
          "| generator", {gb.TYPE_NAME[k]: round(100 * v[0]) for k, v in gb.FORMAS.items()})
    print("   noise rate:", pct(collections.Counter(c["noise_rate"] for c in calls), n),
          "| generator", {k: round(100 * v) for k, v in gb.NOISE_RATE_SHARE.items()})

    print("\n3. Region and age mix: personas as written, the calls' draws, the platform")
    written_r = share(collections.Counter(p["region_n"] for p in personas), len(personas))
    drawn_r = share(collections.Counter(c["persona"]["region_n"] for c in calls), n)
    for r in platform_region:
        print(f"   {r:<20} personas {written_r.get(r, 0):5.1f}%   calls {drawn_r.get(r, 0):5.1f}%   platform {platform_region[r]:5.1f}%")
    written_a = share(collections.Counter(age_band(p["age"]) for p in personas), len(personas))
    drawn_a = share(collections.Counter(age_band(c["persona"]["age"]) for c in calls), n)
    for k in platform_age:
        print(f"   {k:<20} personas {written_a.get(k, 0):5.1f}%   calls {drawn_a.get(k, 0):5.1f}%   platform {platform_age[k]:5.1f}%")
    print(f"   distance to the platform (total variation, points): region {distance(written_r, platform_region):.1f} for the personas, "
          f"{distance(drawn_r, platform_region):.1f} for the calls; age {distance(written_a, platform_age):.1f} and {distance(drawn_a, platform_age):.1f}")

    print("\n4. The replay against the published pairs, call by call")
    stored = {}
    with gzip.open(os.path.join(DATA, "pairs.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            pair = json.loads(line)
            stored.setdefault(pair["call"], pair)
    replay = {c["call"]: c for c in calls}
    differ = collections.Counter()
    for call, pair in stored.items():
        c = replay.get(call)
        if c is None:
            differ["call"] += 1
            continue
        drawn = {"class": gb.CLASS_NAME[c["class"]], "persona_id": c["persona"]["id"], "situation_id": c["situation"]["id"],
                 "register": gb.REGISTER_NAME[c["register"]], "band": gb.BAND_NAME[c["band"]],
                 "channel": gb.CHANNEL_NAME[c["channel"]], "message_type": gb.TYPE_NAME[c["kind"]], "noise_rate": c["noise_rate"]}
        differ.update(k for k, v in drawn.items() if pair[k] != v)
    print(f"   {len(stored):,} calls kept at least one assembled pair; attributes that differ from the replay: "
          + (", ".join(f"{k} {v}" for k, v in differ.items()) if differ else "none"))
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
