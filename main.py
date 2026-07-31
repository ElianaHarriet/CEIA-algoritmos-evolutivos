from src.extract_data import extract_circuit_profile


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        description="Extract F1 circuit profile from FastF1 data"
    )
    parser.add_argument("circuit", help="Grand Prix name (e.g. Spain, Monza)")
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024],
                        help="Years to include")
    parser.add_argument("--output", "-o", default="circuit_profile.json",
                        help="Output JSON path")
    args = parser.parse_args(argv)

    print(f"Extracting profile for {args.circuit} ({args.years})...")
    profile = extract_circuit_profile(args.circuit, args.years)
    profile.save(args.output)
    print(f"Saved to {args.output}")
    print(f"  Total laps: {profile.total_laps}")
    print(f"  Pit loss: {profile.pit_loss_seconds:.2f}s")
    for name, c in profile.compounds.items():
        print(f"  {name}: base={c.base_time:.3f}s, alpha={c.alpha:.4f}, max_laps={c.max_laps:.0f}")


if __name__ == "__main__":
    main()
