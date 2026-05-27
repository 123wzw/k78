"""
测试脚本：生成包含分类特征的测试数据和模型
用于验证 SHAP 解释器对非数值特征的自动编码功能
"""
import pickle
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

np.random.seed(42)

n_samples = 200
n_features = 8

X_num, y = make_classification(
    n_samples=n_samples,
    n_features=n_features,
    n_informative=5,
    n_redundant=2,
    random_state=42
)

feature_names = [f'feature_{i}' for i in range(n_features)]
df = pd.DataFrame(X_num, columns=feature_names)

df['category_color'] = np.random.choice(['red', 'blue', 'green', 'yellow'], size=n_samples)
df['category_size'] = np.random.choice(['small', 'medium', 'large'], size=n_samples)
df['category_grade'] = np.random.choice(['A', 'B', 'C', 'D', 'F'], size=n_samples)

df['target'] = y

df_train = df.sample(frac=0.7, random_state=42)
df_test = df.drop(df_train.index)

df_train.to_csv('train_data.csv', index=False)
df_test.to_csv('test_data.csv', index=False)

print(f"训练数据已保存: train_data.csv ({len(df_train)} 行)")
print(f"测试数据已保存: test_data.csv ({len(df_test)} 行)")
print(f"分类特征列: category_color, category_size, category_grade")
print(f"数值特征列: {feature_names}")
print(f"目标列: target")

X_train = df_train.drop(columns=['target'])
y_train = df_train['target']

X_train_encoded = X_train.copy()
categorical_cols = ['category_color', 'category_size', 'category_grade']
for col in categorical_cols:
    X_train_encoded[col] = X_train_encoded[col].astype('category').cat.codes

model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train_encoded, y_train)

with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\n模型已训练并保存: model.pkl (RandomForestClassifier)")
print("\n使用步骤:")
print("1. 启动 Flask 服务: python app.py")
print("2. 打开 http://localhost:5000")
print("3. 上传 model.pkl, test_data.csv")
print("4. 目标列名填: target")
print("5. 点击 '运行 SHAP 解释'")
print("6. 应该能看到成功消息，并显示自动编码了 3 个分类特征")
