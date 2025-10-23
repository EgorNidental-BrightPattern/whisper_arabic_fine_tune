import argparse
import os
import pandas as pd
import soundfile as sf
import numpy as np
from datasets import Dataset, concatenate_datasets, load_from_disk
from transformers import WhisperProcessor
from multiprocessing import cpu_count
import warnings

# Ignore FutureWarnings from pandas that may occur when creating a slice
warnings.filterwarnings("ignore", category=FutureWarning)

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Prepare the SADA dataset for a specific dialect with audio slicing.")
    parser.add_argument("--sada_path", type=str, required=True, help="Path to the root directory of the SADA dataset.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the processed dataset.")
    parser.add_argument("--dialect", type=str, required=True, help="Dialect to filter by (e.g., 'Najdi').")
    parser.add_argument("--model_id", type=str, default="openai/whisper-small", help="Whisper model ID to load the processor from.")
    parser.add_argument("--num_proc", type=int, default=int(cpu_count() * 2 / 3), help="Number of processes for data processing.")
    parser.add_argument("--chunk_size", type=int, default=1000, help="Number of examples to process in a single chunk.")
    return parser.parse_args()

# Global variables to be accessed by child processes
processor = None
sada_path_global = None

def prepare_batch(batch):
    """
    Reads an audio segment, processes it for Whisper, and tokenizes the transcription.
    """
    global processor, sada_path_global
    try:
        # Construct the full path to the audio file
        full_audio_path = os.path.join(sada_path_global, batch['FileName'])
        
        # Calculate start and end frames (dataset sample rate is 16kHz)
        sample_rate = 16000
        start_frame = int(batch['SegmentStart'] * sample_rate)
        end_frame = int(batch['SegmentEnd'] * sample_rate)
        
        # Read only the required audio segment
        audio, sr = sf.read(full_audio_path, start=start_frame, stop=end_frame, dtype="float32")
        
        if sr != sample_rate:
            raise ValueError(f"Unexpected sample rate {sr} for file {full_audio_path}")

        # Process the audio and text
        batch["input_features"] = processor.feature_extractor(audio, sampling_rate=sample_rate).input_features[0]
        batch["labels"] = processor.tokenizer(batch["ProcessedText"], return_tensors="np").input_ids[0]
        
    except Exception as e:
        print(f"[WARNING] Failed to process segment from {batch.get('FileName', 'N/A')}: {e}")
        # Return "empty" data to avoid interrupting the entire process
        batch["input_features"] = np.zeros((80, 3000), dtype=np.float32)
        batch["labels"] = processor.tokenizer("", return_tensors="np").input_ids[0]
        
    return batch

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    global processor, sada_path_global
    # Initialize processor and path as global variables
    processor = WhisperProcessor.from_pretrained(args.model_id, language="ar", task="transcribe")
    sada_path_global = os.path.abspath(args.sada_path)

    print(f"▶ Processing for dialect: {args.dialect}")
    print(f"▶ Using processor from model: {args.model_id}")

    for split in ["train", "valid"]:
        print(f"\n===== Processing split: {split} =====")
        
        # 1. Load and filter CSV data
        csv_path = os.path.join(sada_path_global, f"{split}.csv")
        if not os.path.exists(csv_path):
            print(f"[ERROR] CSV file not found: {csv_path}")
            continue
            
        df = pd.read_csv(csv_path)
        dialect_df = df[df['SpeakerDialect'] == args.dialect].copy()
        dialect_df.dropna(subset=['ProcessedText'], inplace=True)
        
        if len(dialect_df) == 0:
            print(f"No records found for dialect '{args.dialect}' in {split}.csv. Skipping.")
            continue
            
        print(f"Found {len(dialect_df)} records for dialect '{args.dialect}'.")
        raw_dataset = Dataset.from_pandas(dialect_df)

        # 2. Process the dataset in chunks
        split_dir = os.path.join(args.output_dir, split)
        os.makedirs(split_dir, exist_ok=True)

        for start in range(0, len(raw_dataset), args.chunk_size):
            end = min(start + args.chunk_size, len(raw_dataset))
            chunk_file = os.path.join(split_dir, f"{start}_{end}")

            if os.path.exists(chunk_file):
                print(f"Skipping chunk {start}-{end}, already processed.")
                continue

            print(f"Processing chunk {start}-{end}...")
            chunk = raw_dataset.select(range(start, end))
            
            processed_chunk = chunk.map(
                prepare_batch,
                remove_columns=chunk.column_names,
                num_proc=args.num_proc
            )
            processed_chunk.save_to_disk(chunk_file)
            print(f"Saved chunk {start}-{end} -> {chunk_file}")
            
        # 3. Merge all processed chunks
        print(f"▶ Merging chunks for split '{split}' ...")
        
        chunk_dirs = [os.path.join(split_dir, f) for f in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, f))]
        if not chunk_dirs:
            print(f"No processed chunks found for '{split}'.")
            continue

        processed_chunks = [load_from_disk(chunk_dir) for chunk_dir in chunk_dirs]
        full_split_dataset = concatenate_datasets(processed_chunks)
        
        final_save_path = os.path.join(args.output_dir, f"{split}_final")
        full_split_dataset.save_to_disk(final_save_path)
        print(f"▶ Final dataset for '{split}' saved to -> {final_save_path}")

    print("\nProcessing finished.")

if __name__ == "__main__":
    main()