import argparse
import os
import evaluate
import torch
from datasets import load_from_disk
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    PreTrainedTokenizerBase
)
 
class DataCollatorForWhisper:
    def __init__(self, processor: WhisperProcessor, label_pad_token_id=-100):
        self.processor = processor
        self.label_pad_token_id = label_pad_token_id

 
    # def __call__(self, features):
    #     # --- НАЧАЛО ИЗМЕНЕНИЯ ---
    #     # Логгируем размеры первых нескольких спектрограмм в батче
    #     print("--- New Batch ---")
    #     for i, feature in enumerate(features[:3]): # Печатаем размеры для первых 3-х элементов
    #         raw_feature = feature["input_features"]
    #         # Спектрограмма хранится как список списков (80 x длина)
    #         shape = (len(raw_feature), len(raw_feature[0]) if raw_feature else (0,0))
    #         print(f"Shape of raw input_features[{i}]: {shape}")
    #     # --- КОНЕЦ ИЗМЕНЕНИЯ ---

    #     inputs = [torch.tensor(f["input_features"], dtype=torch.float).T for f in features]  # (time, 80)
    #     input_batch = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)  # (batch, time, 80)
 
    #     labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
    #     labels_batch = torch.nn.utils.rnn.pad_sequence(
    #         labels, batch_first=True, padding_value=self.processor.tokenizer.pad_token_id
    #     )
    #     labels_batch[labels_batch == self.processor.tokenizer.pad_token_id] = -100

 
    #     return {"input_features": input_batch, "labels": labels_batch}

    def __call__(self, features):
        # Разделяем features и labels
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]
 
        # Используем встроенный метод feature_extractor.pad для корректного паддинга аудио
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
 
        # Используем встроенный метод tokenizer.pad для корректного паддинга меток
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
 
        # Заменяем padding-токены в метках на -100, чтобы они игнорировались при подсчете loss
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
 
        # Добавляем обработанные метки и attention_mask обратно в батч
        batch["labels"] = labels
        batch["decoder_attention_mask"] = labels_batch["attention_mask"]
 
        return batch

 

 
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, required=True, help="Pretrained Whisper model ID")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to preprocessed dataset")
    parser.add_argument("--output_dir", type=str, default="./whisper-arabic-ft")
    parser.add_argument("--gpu_id", type=str, default=None, help="GPU index to use (e.g., '0' or '1'). Sets CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--save_strategy", type=str, default="epoch", choices=["epoch", "steps"])
    parser.add_argument("--evaluation_strategy", type=str, default="epoch", choices=["epoch", "steps"])
    parser.add_argument("--save_total_limit", type=int, default=2, help="Keep only last N checkpoints")
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--num_beams", type=int, default=2)
    parser.add_argument("--freeze_encoder", action="store_true", help="Freeze the encoder during training.")
    parser.add_argument("--dataloader_num_workers", type=int, default=0, help="Number of workers for data loading.")
    return parser.parse_args()

 

 
def main():
    args = parse_args()
 
    # Set the target GPU if the --gpu_id argument is provided
    # This must be done before initializing any models or the trainer
    if args.gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
        print(f"Running on GPU: {args.gpu_id}")

    ds = {
        "train": load_from_disk(os.path.join(args.dataset_dir, "train_full")),
        "validation": load_from_disk(os.path.join(args.dataset_dir, "validation_full"))
    }
 
    processor = WhisperProcessor.from_pretrained(args.model_id, language="ar", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model_id)
 
    if args.freeze_encoder:
        print("Freezing the encoder's weights.")
        model.freeze_encoder()
 
    model.config.suppress_tokens = []
 
    wer_metric = evaluate.load("wer")
 
 
    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}
 
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        eval_strategy=args.evaluation_strategy,
        save_total_limit=args.save_total_limit,
        predict_with_generate=True,
        generation_max_length=225,
        generation_num_beams=args.num_beams,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=False,
        dataloader_num_workers=args.dataloader_num_workers,
    )
 
    data_collator = DataCollatorForWhisper(processor=processor)
 
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=processor.tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )
 
    trainer.train()
 
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
 
if __name__ == "__main__":
    main()