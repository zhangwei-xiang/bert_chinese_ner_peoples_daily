import json
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForTokenClassification
from sklearn.metrics import classification_report
import numpy as np

# ================= 1. 全局固定参数与路径 =================
MAX_LEN = 128
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 2e-5

# 路径配置
DATA_DIR = r"C:\Users\PC\Desktop\peoples_daily"
MODEL_PATH = r"D:\BaiduNetdiskDownload20260517\bert-base-chinese\bert-base-chinese"
LABEL_FILE = os.path.join(DATA_DIR, "label_names.json")

# 【新增】定义模型保存路径
# 建议保存在你的项目目录下，方便管理
SAVE_MODEL_PATH = os.path.join(DATA_DIR, "my_ner_model_saved")

# 设备检测
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ================= 2. 自定义 Dataset =================
class NERDataset(Dataset):
    def __init__(self, file_path, tokenizer, label2id, max_len):
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len
        self.data = []

        # 修复 JSON 读取逻辑：兼容标准 JSON 数组格式 [...]
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if content.startswith('['):
                    # 如果是标准 JSON 数组，一次性加载
                    self.data = json.loads(content)
                else:
                    # 如果是 JSONL (每行一个对象)，逐行加载
                    for line in content.split('\n'):
                        if line.strip():
                            self.data.append(json.loads(line))
        except Exception as e:
            print(f"Error loading {file_path}: {e}")

        print(f"Loaded {len(self.data)} samples from {os.path.basename(file_path)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        tokens = item['tokens']
        labels = item['ner_tags']

        # 截断
        if len(tokens) > self.max_len - 2:
            tokens = tokens[:self.max_len - 2]
            labels = labels[:self.max_len - 2]

        # 编码
        inputs = self.tokenizer(
            tokens,
            is_split_into_words=True,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        # 处理标签：加上 [CLS] 和 [SEP] 对应的填充位 (-100)
        label_ids = [-100] + [self.label2id.get(l, -100) for l in labels] + [-100]

        # 填充标签到 max_len
        padding_length = self.max_len - len(label_ids)
        label_ids += [-100] * padding_length

        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': torch.tensor(label_ids, dtype=torch.long)
        }

# ================= 3. 主程序入口 =================
if __name__ == "__main__":
    # 1. 加载标签映射
    with open(LABEL_FILE, 'r', encoding='utf-8') as f:
        label_list = json.load(f)
    label2id = {label: i for i, label in enumerate(label_list)}
    id2label = {i: label for i, label in enumerate(label_list)}
    num_labels = len(label_list)

    # 2. 加载 Tokenizer 和 Model
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForTokenClassification.from_pretrained(
        MODEL_PATH,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id
    ).to(DEVICE)

    # 3. 准备数据
    train_dataset = NERDataset(os.path.join(DATA_DIR, "train.json"), tokenizer, label2id, MAX_LEN)
    val_dataset = NERDataset(os.path.join(DATA_DIR, "validation.json"), tokenizer, label2id, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 4. 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # ================= 训练循环 =================
    print("Start Training...")
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            # 强制 return_dict=True 确保返回对象有 .loss 属性
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                return_dict=True
            )

            loss = outputs.loss
            total_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

    # ================= 验证循环 =================
    print("Start Validation...")
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            # 验证时不传 labels，只拿 logits
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            logits = outputs.logits

            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            true_labels = labels.cpu().numpy()

            # 过滤掉 padding (-100)
            for p, t in zip(preds, true_labels):
                valid_indices = t != -100
                all_preds.extend(p[valid_indices].tolist())
                all_labels.extend(t[valid_indices].tolist())

    # 打印报告
    target_names = [id2label[i] for i in range(num_labels)]
    print(classification_report(all_labels, all_preds, target_names=target_names))

    # ================= 5. 保存模型 (新增部分) =================
    print(f"\nSaving model to: {SAVE_MODEL_PATH} ...")

    # 创建保存目录（如果不存在）
    if not os.path.exists(SAVE_MODEL_PATH):
        os.makedirs(SAVE_MODEL_PATH)

    # 保存模型权重和配置
    model.save_pretrained(SAVE_MODEL_PATH)

    # 保存分词器 (Tokenizer) - 这一步很重要，推理时需要用到
    tokenizer.save_pretrained(SAVE_MODEL_PATH)

    print("Model saved successfully!")
    print(f"You can load it later using: BertForTokenClassification.from_pretrained('{SAVE_MODEL_PATH}')")