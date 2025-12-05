"""Test reading the dataset summary file with proper encoding"""
from pathlib import Path

# Set paths
output_dir = Path('output/frames')
frame_files = sorted(list(output_dir.glob('frame_*.png')))

print(f"Total frames generated: {len(frame_files)}")

# Read and display dataset summary
summary_file = output_dir / 'dataset_summary.txt'
if summary_file.exists():
    # Try different encodings to handle special characters
    encodings = ['utf-8', 'latin-1', 'windows-1252', 'iso-8859-1']
    content = None

    for encoding in encodings:
        try:
            with open(summary_file, 'r', encoding=encoding) as f:
                content = f.read()
            print(f"Successfully read file using {encoding} encoding")
            break
        except UnicodeDecodeError:
            continue

    if content:
        print("\n" + "="*50)
        print("Dataset Summary:")
        print("="*50)
        print(content)
    else:
        print("Could not read the summary file with any common encoding")
else:
    print(f"Summary file not found at: {summary_file}")