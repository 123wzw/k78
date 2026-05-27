import os
import pickle
import tempfile
import json
import base64
from io import BytesIO

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory
from sklearn.base import is_classifier, is_regressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024  # 64 MB

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = os.path.join(UPLOAD_FOLDER, 'model.pkl')
CSV_PATH = os.path.join(UPLOAD_FOLDER, 'data.csv')
TRAIN_CSV_PATH = os.path.join(UPLOAD_FOLDER, 'train_data.csv')
ENCODER_PATH = os.path.join(UPLOAD_FOLDER, 'encoders.pkl')

_encoders_cache = {}
_feature_order_cache = None


def save_encoders(encoders, feature_order):
    global _encoders_cache, _feature_order_cache
    _encoders_cache = encoders
    _feature_order_cache = feature_order
    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump({'encoders': encoders, 'feature_order': feature_order}, f)


def load_encoders():
    global _encoders_cache, _feature_order_cache
    if _encoders_cache:
        return _encoders_cache, _feature_order_cache
    if os.path.exists(ENCODER_PATH):
        try:
            with open(ENCODER_PATH, 'rb') as f:
                data = pickle.load(f)
                _encoders_cache = data.get('encoders', {})
                _feature_order_cache = data.get('feature_order')
                return _encoders_cache, _feature_order_cache
        except Exception:
            pass
    return {}, None


def encode_categorical_features(df, target_col=None, is_training=True):
    """
    自动检测并编码非数值型（分类）特征。
    返回编码后的 DataFrame、编码信息字典。
    """
    encoders, _ = load_encoders() if not is_training else ({}, None)
    result_df = df.copy()
    encoding_info = []

    feature_cols = [c for c in result_df.columns if c != target_col]

    for col in feature_cols:
        if result_df[col].dtype == 'object' or str(result_df[col].dtype).startswith('category'):
            if is_training:
                le = LabelEncoder()
                result_df[col] = le.fit_transform(result_df[col].astype(str))
                encoders[col] = le
                mapping = dict(zip(le.classes_, le.transform(le.classes_).tolist()))
            else:
                if col in encoders:
                    le = encoders[col]
                    unseen_mask = ~result_df[col].astype(str).isin(le.classes_)
                    if unseen_mask.any():
                        result_df.loc[unseen_mask, col] = le.classes_[0]
                    result_df[col] = le.transform(result_df[col].astype(str))
                    mapping = dict(zip(le.classes_, le.transform(le.classes_).tolist()))
                else:
                    le = LabelEncoder()
                    result_df[col] = le.fit_transform(result_df[col].astype(str))
                    mapping = dict(zip(le.classes_, le.transform(le.classes_).tolist()))
            encoding_info.append({
                'column': col,
                'mapping': mapping,
                'num_categories': len(mapping)
            })

    if target_col and target_col in result_df.columns:
        if result_df[target_col].dtype == 'object' or str(result_df[target_col].dtype).startswith('category'):
            if is_training:
                le = LabelEncoder()
                result_df[target_col] = le.fit_transform(result_df[target_col].astype(str))
                encoders[f'__target__{target_col}'] = le
            elif f'__target__{target_col}' in encoders:
                le = encoders[f'__target__{target_col}']
                result_df[target_col] = le.transform(result_df[target_col].astype(str))

    if is_training:
        save_encoders(encoders, feature_cols)

    return result_df, encoding_info


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)


def save_model(model):
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)


def is_model_trained(model):
    try:
        if hasattr(model, 'predict'):
            return True
    except Exception:
        pass
    return False


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/upload-model', methods=['POST'])
def upload_model():
    if 'model' not in request.files:
        return jsonify({'error': '未找到模型文件'}), 400
    file = request.files['model']
    if file.filename == '':
        return jsonify({'error': '未选择文件'}), 400
    try:
        model = pickle.load(file)
    except Exception as e:
        return jsonify({'error': f'模型加载失败: {str(e)}'}), 400
    save_model(model)
    trained = is_model_trained(model)
    return jsonify({
        'message': '模型上传成功',
        'model_type': type(model).__name__,
        'is_trained': trained,
    })


@app.route('/api/upload-csv', methods=['POST'])
def upload_csv():
    if 'csv' not in request.files:
        return jsonify({'error': '未找到 CSV 文件'}), 400
    file = request.files['csv']
    if file.filename == '':
        return jsonify({'error': '未选择文件'}), 400
    try:
        df = pd.read_csv(file)
    except Exception as e:
        return jsonify({'error': f'CSV 加载失败: {str(e)}'}), 400
    df.to_csv(CSV_PATH, index=False)
    return jsonify({
        'message': 'CSV 上传成功',
        'columns': list(df.columns),
        'rows': len(df),
    })


@app.route('/api/upload-train-csv', methods=['POST'])
def upload_train_csv():
    if 'csv' not in request.files:
        return jsonify({'error': '未找到训练数据 CSV 文件'}), 400
    file = request.files['csv']
    if file.filename == '':
        return jsonify({'error': '未选择文件'}), 400
    try:
        df = pd.read_csv(file)
    except Exception as e:
        return jsonify({'error': f'CSV 加载失败: {str(e)}'}), 400
    df.to_csv(TRAIN_CSV_PATH, index=False)
    return jsonify({
        'message': '训练数据上传成功',
        'columns': list(df.columns),
        'rows': len(df),
    })


@app.route('/api/train', methods=['POST'])
def train_model():
    model = load_model()
    if model is None:
        return jsonify({'error': '请先上传模型'}), 400

    target_col = request.json.get('target_column')
    if not target_col:
        return jsonify({'error': '请指定目标列名'}), 400

    if not os.path.exists(TRAIN_CSV_PATH):
        return jsonify({'error': '请先上传训练数据 CSV'}), 400

    try:
        df = pd.read_csv(TRAIN_CSV_PATH)
    except Exception as e:
        return jsonify({'error': f'训练数据加载失败: {str(e)}'}), 400

    if target_col not in df.columns:
        return jsonify({'error': f'目标列 "{target_col}" 不存在'}), 400

    df, encoding_info = encode_categorical_features(df, target_col=target_col, is_training=True)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    try:
        model.fit(X, y)
    except Exception as e:
        return jsonify({'error': f'训练失败: {str(e)}'}), 400

    save_model(model)
    return jsonify({
        'message': '模型训练成功',
        'model_type': type(model).__name__,
        'feature_count': X.shape[1],
        'encoding_info': encoding_info,
        'encoded_columns': [e['column'] for e in encoding_info],
    })


@app.route('/api/status', methods=['GET'])
def status():
    model_exists = os.path.exists(MODEL_PATH)
    csv_exists = os.path.exists(CSV_PATH)
    train_csv_exists = os.path.exists(TRAIN_CSV_PATH)

    model = None
    is_trained = False
    model_type = None
    if model_exists:
        try:
            model = load_model()
            is_trained = is_model_trained(model)
            model_type = type(model).__name__
        except Exception:
            pass

    return jsonify({
        'model_exists': model_exists,
        'model_type': model_type,
        'is_trained': is_trained,
        'csv_exists': csv_exists,
        'train_csv_exists': train_csv_exists,
    })


@app.route('/api/explain', methods=['POST'])
def explain():
    model = load_model()
    if model is None:
        return jsonify({'error': '请先上传模型'}), 400

    if not is_model_trained(model):
        return jsonify({'error': '模型尚未训练，请先训练模型'}), 400

    if not os.path.exists(CSV_PATH):
        return jsonify({'error': '请先上传测试数据 CSV'}), 400

    sample_index = request.json.get('sample_index', 0)

    try:
        df = pd.read_csv(CSV_PATH)
    except Exception as e:
        return jsonify({'error': f'CSV 加载失败: {str(e)}'}), 400

    target_col = request.json.get('target_column')
    df, encoding_info = encode_categorical_features(df, target_col=target_col, is_training=False)

    if target_col and target_col in df.columns:
        X = df.drop(columns=[target_col])
    else:
        X = df.copy()

    if sample_index >= len(X) or sample_index < 0:
        sample_index = 0

    try:
        import shap
    except ImportError:
        return jsonify({'error': 'SHAP 库未安装，请先安装 shap: pip install shap'}), 400

    try:
        is_cls = is_classifier(model)
        is_reg = is_regressor(model)

        if is_cls:
            try:
                explainer = shap.TreeExplainer(model)
            except Exception:
                try:
                    background = shap.kmeans(X, min(100, len(X)))
                    explainer = shap.KernelExplainer(model.predict_proba, background)
                except Exception:
                    explainer = shap.Explainer(model, X)
        else:
            try:
                explainer = shap.TreeExplainer(model)
            except Exception:
                try:
                    background = shap.kmeans(X, min(100, len(X)))
                    explainer = shap.KernelExplainer(model.predict, background)
                except Exception:
                    explainer = shap.Explainer(model, X)

        shap_values = explainer.shap_values(X)

        if isinstance(shap_values, list):
            shap_values_for_importance = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        else:
            shap_values_for_importance = shap_values

        if isinstance(shap_values_for_importance, list):
            sv_2d = shap_values_for_importance[1] if len(shap_values_for_importance) > 1 else shap_values_for_importance[0]
        else:
            sv_2d = shap_values_for_importance

        mean_abs_shap = np.mean(np.abs(sv_2d), axis=0)
        feature_names = list(X.columns)
        importance_pairs = sorted(
            zip(feature_names, mean_abs_shap.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        global_importance = {
            'features': [p[0] for p in importance_pairs],
            'importance': [p[1] for p in importance_pairs],
        }

        expected_value = explainer.expected_value
        if isinstance(expected_value, list):
            expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]

        single_shap = sv_2d[sample_index]
        single_values = X.iloc[sample_index].tolist()

        single_feature_names = feature_names
        single_shap_values = single_shap.tolist()
        single_feature_values = [str(v) for v in single_values]

        prediction = model.predict(X.iloc[[sample_index]])[0]

        return jsonify({
            'global_importance': global_importance,
            'force_plot': {
                'expected_value': float(expected_value) if not isinstance(expected_value, (list, np.ndarray)) else float(expected_value[0]) if hasattr(expected_value, '__iter__') else float(expected_value),
                'shap_values': single_shap_values,
                'feature_names': single_feature_names,
                'feature_values': single_feature_values,
                'prediction': float(prediction) if isinstance(prediction, (np.integer, np.floating)) else str(prediction),
                'sample_index': sample_index,
                'total_samples': len(X),
            },
            'encoding_info': encoding_info,
            'encoded_columns': [e['column'] for e in encoding_info],
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'SHAP 解释失败: {str(e)}'}), 400


def compute_single_sample_shap(model, X, sample_index=None, single_row=None):
    """
    计算单样本的 SHAP 值和预测结果
    返回: (shap_values, expected_value, prediction, feature_names)
    """
    import shap
    is_cls = is_classifier(model)
    is_reg = is_regressor(model)

    if single_row is not None:
        X_for_background = X
        X_for_shap = pd.DataFrame([single_row], columns=X.columns)
        idx = 0
    else:
        X_for_background = X
        X_for_shap = X
        idx = sample_index

    if is_cls:
        try:
            explainer = shap.TreeExplainer(model)
        except Exception:
            try:
                background = shap.kmeans(X_for_background, min(50, len(X_for_background)))
                explainer = shap.KernelExplainer(model.predict_proba, background)
            except Exception:
                explainer = shap.Explainer(model, X_for_background)
    else:
        try:
            explainer = shap.TreeExplainer(model)
        except Exception:
            try:
                background = shap.kmeans(X_for_background, min(50, len(X_for_background)))
                explainer = shap.KernelExplainer(model.predict, background)
            except Exception:
                explainer = shap.Explainer(model, X_for_background)

    shap_values = explainer.shap_values(X_for_shap)

    if isinstance(shap_values, list):
        sv_2d = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        sv_2d = shap_values

    expected_value = explainer.expected_value
    if isinstance(expected_value, list):
        expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]

    single_shap = sv_2d[idx]
    feature_names = list(X.columns)
    prediction = model.predict(X_for_shap.iloc[[idx]])[0]

    return {
        'shap_values': single_shap.tolist(),
        'expected_value': float(expected_value) if not isinstance(expected_value, (list, np.ndarray))
                        else float(expected_value[0]) if hasattr(expected_value, '__iter__')
                        else float(expected_value),
        'prediction': float(prediction) if isinstance(prediction, (np.integer, np.floating)) else str(prediction),
        'feature_names': feature_names,
        'feature_values': [str(v) for v in X_for_shap.iloc[idx].tolist()],
    }


@app.route('/api/counterfactual', methods=['POST'])
def counterfactual():
    """
    反事实解释 API
    接收: sample_index, modified_features (dict), target_column
    返回: 原始样本和修改后样本的 SHAP 值、预测结果对比
    """
    model = load_model()
    if model is None:
        return jsonify({'error': '请先上传模型'}), 400

    if not is_model_trained(model):
        return jsonify({'error': '模型尚未训练，请先训练模型'}), 400

    if not os.path.exists(CSV_PATH):
        return jsonify({'error': '请先上传测试数据 CSV'}), 400

    data = request.json or {}
    sample_index = data.get('sample_index', 0)
    modified_features = data.get('modified_features', {})
    target_col = data.get('target_column')

    try:
        df = pd.read_csv(CSV_PATH)
    except Exception as e:
        return jsonify({'error': f'CSV 加载失败: {str(e)}'}), 400

    df, encoding_info = encode_categorical_features(df, target_col=target_col, is_training=False)

    if target_col and target_col in df.columns:
        X = df.drop(columns=[target_col])
    else:
        X = df.copy()

    if sample_index >= len(X) or sample_index < 0:
        sample_index = 0

    try:
        original = compute_single_sample_shap(model, X, sample_index=sample_index)

        modified_row = X.iloc[sample_index].copy()
        changed_features = []
        for col, new_val in modified_features.items():
            if col in modified_row.index:
                try:
                    orig_val = modified_row[col]
                    new_val_converted = type(orig_val)(new_val)
                    if new_val_converted != orig_val:
                        modified_row[col] = new_val_converted
                        changed_features.append({
                            'feature': col,
                            'original': str(orig_val),
                            'modified': str(new_val_converted)
                        })
                except Exception:
                    pass

        modified = compute_single_sample_shap(model, X, single_row=modified_row)

        shap_diff = [
            modified['shap_values'][i] - original['shap_values'][i]
            for i in range(len(original['shap_values']))
        ]

        return jsonify({
            'original': original,
            'modified': modified,
            'changed_features': changed_features,
            'shap_diff': shap_diff,
            'prediction_changed': original['prediction'] != modified['prediction'],
            'prediction_delta': float(modified['prediction']) - float(original['prediction'])
                if isinstance(original['prediction'], (int, float)) and isinstance(modified['prediction'], (int, float))
                else None,
            'encoding_info': encoding_info,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'反事实计算失败: {str(e)}'}), 400


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)