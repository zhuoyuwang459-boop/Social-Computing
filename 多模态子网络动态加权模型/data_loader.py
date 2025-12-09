import pandas as pd
import os

class DataLoader:
    def __init__(self, data_dir):
        """
        初始化数据加载器
        :param data_dir: 数据集文件夹路径（包含train.csv/val.csv/test.csv）
        """
        self.data_dir = data_dir
        self.train_path = os.path.join(data_dir, "train.csv")
        self.val_path = os.path.join(data_dir, "val.csv")
        self.test_path = os.path.join(data_dir, "test.csv")

    def load_train(self):
        """加载训练集"""
        return self._load_csv(self.train_path, "训练集")

    def load_val(self):
        """加载验证集"""
        return self._load_csv(self.val_path, "验证集")

    def load_test(self):
        """加载测试集"""
        return self._load_csv(self.test_path, "测试集")

    def _load_csv(self, path, name):
        """内部辅助函数：加载单个CSV并打印信息"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name}文件不存在：{path}")
        df = pd.read_csv(path, encoding="utf-8-sig")
        print(f"✅ 加载{name}：{len(df)}条样本，包含列：{df.columns.tolist()}")
        return df