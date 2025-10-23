import argparse
import os
import soundfile as sf
import librosa
import numpy as np
from datasets import load_dataset, concatenate_datasets, load_from_disk
from transformers import WhisperProcessor
from multiprocessing import cpu_count


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, required=True, help="Pretrained Whisper model ID")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--validation_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="data/preprocessed_dataset")
    parser.add_argument("--num_proc", type=int, default=cpu_count())
    parser.add_argument("--chunk_size", type=int, default=10000)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"▶ Using model: {args.model_id}")
 
    data_files = {"train": args.train_file, "validation": args.validation_file}
    ds = load_dataset("json", data_files=data_files)


    processor = WhisperProcessor.from_pretrained(args.model_id, language="ar", task="transcribe")


    def prepare_batch(batch):
        try:
            audio, sr = sf.read(batch["audio"], dtype="float32")
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            batch["input_features"] = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
            batch["labels"] = processor.tokenizer(batch["text"], return_tensors="np").input_ids[0]
        except Exception as e:
            print(f"[Warning] Failed processing {batch['audio']}: {e}")
            batch["input_features"] = np.zeros((80, 300), dtype=np.float32)  # dummy
            batch["labels"] = processor.tokenizer("", return_tensors="np").input_ids[0]
        return batch
 
    for split in ["train", "validation"]:
        split_dir = os.path.join(args.output_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        dataset_len = len(ds[split])
 
        processed_chunks = {f for f in os.listdir(split_dir) if f.endswith(".arrow")}
 
        for start in range(0, dataset_len, args.chunk_size):
            end = min(start + args.chunk_size, dataset_len)
            chunk_file = os.path.join(split_dir, f"{start}_{end}")


            if os.path.exists(chunk_file):
                print(f"Skipping chunk {start}-{end}, already processed")
                continue


            print(f"Processing chunk {start}-{end} ...")
            chunk = ds[split].select(range(start, end))
            chunk = chunk.map(
                prepare_batch,
                remove_columns=chunk.column_names,
                num_proc=args.num_proc
            )
            chunk.save_to_disk(chunk_file)
            print(f"Saved chunk {start}-{end} -> {chunk_file}")


        # Merge all chunks for this split
        print(f"▶ Merging chunks for split '{split}' ...")
        chunks = [load_from_disk(os.path.join(split_dir, f))
            for f in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, f))]
        full_split = concatenate_datasets(chunks)
        full_split.save_to_disk(os.path.join(args.output_dir, f"{split}_full"))
        print(f"▶ Saved full split '{split}' -> {os.path.join(args.output_dir, f'{split}_full')}")


    print("Preprocessing done.")



if __name__ == "__main__":
    main()