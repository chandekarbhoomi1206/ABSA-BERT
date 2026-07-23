import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import convert_semeval_xml, load_csv, stratified_split


def main():
    parser = argparse.ArgumentParser(description="Prepare CSV, SemEval XML, or the Kaggle mirror")
    parser.add_argument("--input")
    parser.add_argument("--kaggle-dir", help="Folder containing Laptop_Train_v2.xml and Restaurants_Train_v2.xml")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "semeval2014_absa.csv"
    if args.kaggle_dir:
        import pandas as pd
        root = Path(args.kaggle_dir)
        if not root.exists():
            parser.error(f"dataset folder does not exist: {root}")
        frames = []
        for domain, filename in (("laptop", "Laptop_Train_v2.xml"),
                                 ("restaurant", "Restaurants_Train_v2.xml")):
            matches = list(root.rglob(filename))
            if not matches:
                parser.error(
                    f"Could not find {filename} inside {root}. Download the labelled SemEval-2014 "
                    "Laptop and Restaurant training XML files and keep their original filenames."
                )
            temporary = output / f"{domain}.csv"
            frame = convert_semeval_xml(matches[0], temporary)
            if frame.empty:
                parser.error(f"No labelled aspect terms were read from {matches[0]}")
            frame["domain"] = domain
            frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(csv_path, index=False)
    elif not args.input:
        parser.error("provide --input or --kaggle-dir")
    elif Path(args.input).suffix.lower() == ".xml":
        convert_semeval_xml(args.input, csv_path)
    else:
        load_csv(args.input).to_csv(csv_path, index=False)
    df = load_csv(csv_path)
    for name, frame in zip(("train", "validation", "test"), stratified_split(df)):
        frame.to_csv(output / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
