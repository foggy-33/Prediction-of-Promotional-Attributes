import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

try:
    from xgboost import XGBClassifier
except Exception as exc:
    raise RuntimeError(
        "xgboost not available in current environment. Please install xgboost first."
    ) from exc


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "marketdata.csv"
OUT_DIR = BASE_DIR / "analysis_output"
OUT_DIR.mkdir(exist_ok=True)

def configure_chinese_font():
    """配置 Matplotlib 中文字体（优先加载系统字体文件）。"""
    # 常见 Windows 中文字体文件，优先级从高到低
    font_files = [
        Path("C:/Windows/Fonts/msyh.ttc"),   # 微软雅黑
        Path("C:/Windows/Fonts/simhei.ttf"), # 黑体
        Path("C:/Windows/Fonts/simsun.ttc"), # 宋体
    ]
    loaded_names = []
    for fp in font_files:
        if fp.exists():
            try:
                font_manager.fontManager.addfont(str(fp))
                loaded_names.append(font_manager.FontProperties(fname=str(fp)).get_name())
            except Exception:
                pass

    # 兜底：从已安装字体名中选
    available_font_names = {f.name for f in font_manager.fontManager.ttflist}
    preferred_zh_fonts = loaded_names + [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
    ]
    selected_font = next((f for f in preferred_zh_fonts if f in available_font_names), None)

    if selected_font:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [selected_font, "DejaVu Sans"]
    else:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


configure_chinese_font()


def read_csv_with_fallback(path: Path) -> pd.DataFrame:
    # 兼容不同编码的数据文件
    encodings = ["utf-8", "utf-8-sig", "gbk", "gb18030"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as err:
            last_err = err
    raise RuntimeError(f"Unable to read CSV: {path}, last error: {last_err}")


def find_col(df: pd.DataFrame, candidates: list[str], contains_only: bool = True) -> str:
    # 按候选字段名自动识别真实列名（精确匹配优先，其次模糊匹配）
    cols = [c.strip() for c in df.columns]
    lower_to_raw = {c.lower(): raw for c, raw in zip(cols, df.columns)}
    for cand in candidates:
        if cand.lower() in lower_to_raw:
            return lower_to_raw[cand.lower()]
    if contains_only:
        for cand in candidates:
            for c, raw in zip(cols, df.columns):
                if cand.lower() in c.lower():
                    return raw
    raise KeyError(f"Cannot find column from candidates: {candidates}")


def to_binary_series(s: pd.Series) -> pd.Series:
    # 将“是否促销”统一映射到 0/1
    if s.dropna().empty:
        return s
    if np.issubdtype(s.dropna().dtype, np.number):
        return (s.astype(float) > 0).astype(int)
    mapping = {
        "是": 1,
        "否": 0,
        "促销": 1,
        "非促销": 0,
        "yes": 1,
        "no": 0,
        "y": 1,
        "n": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
    }
    normalized = s.astype(str).str.strip().str.lower()
    return normalized.map(mapping)


def clean_numeric(s: pd.Series) -> pd.Series:
    # 清洗金额/数量等字段中的逗号、空格并转为数值
    if np.issubdtype(s.dtype, np.number):
        return s.astype(float)
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False).str.replace(" ", "", regex=False),
        errors="coerce",
    )


def main():
    # 1) 读取数据并识别核心字段
    df = read_csv_with_fallback(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]

    col_big = find_col(df, ["大类名称", "商品大类", "大类"])
    col_small = find_col(df, ["小类名称", "商品小类", "小类"])
    col_type = find_col(df, ["商品类型", "类型"])
    col_price = find_col(df, ["商品单价", "单价"])
    col_qty = find_col(df, ["销售数量", "销量", "数量"])
    col_customer = find_col(df, ["客单量", "客单"])
    col_promo = find_col(df, ["是否促销", "促销标记", "促销", "is_promotion"])
    col_sales = find_col(df, ["销售金额", "实收金额", "金额", "销售额"])
    col_spec = find_col(df, ["规格", "商品规格"])

    # 2) 仅保留分析所需字段并完成基础清洗
    used_cols = [col_big, col_small, col_type, col_price, col_qty, col_customer, col_promo, col_sales, col_spec]
    d = df[used_cols].copy()

    d[col_price] = clean_numeric(d[col_price])
    d[col_qty] = clean_numeric(d[col_qty])
    d[col_customer] = clean_numeric(d[col_customer])
    d[col_sales] = clean_numeric(d[col_sales])
    d[col_promo] = to_binary_series(d[col_promo])

    # 3) XGBoost 促销预测：构建训练测试集，并使用 scale_pos_weight 处理类别不均衡
    model_df = d.dropna(subset=[col_big, col_small, col_type, col_price, col_qty, col_customer, col_promo]).copy()
    model_df[col_promo] = model_df[col_promo].astype(int)

    X = model_df[[col_big, col_small, col_type, col_price, col_qty, col_customer]]
    y = model_df[col_promo]

    categorical_features = [col_big, col_small, col_type]
    numeric_features = [col_price, col_qty, col_customer]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = (neg / pos) if pos > 0 else 1.0

    # 类别特征做 One-Hot，数值特征做缺失值填补
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
            (
                "num",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                numeric_features,
            ),
        ]
    )

    # XGBoost 二分类模型
    xgb_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        scale_pos_weight=scale_pos_weight,
        n_jobs=4,
    )

    xgb_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", xgb_model),
        ]
    )
    xgb_pipe.fit(X_train, y_train)

    y_pred = xgb_pipe.predict(X_test)
    y_prob = xgb_pipe.predict_proba(X_test)[:, 1]

    # 评估分类效果
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "train_positive_samples": pos,
        "train_negative_samples": neg,
        "scale_pos_weight": float(scale_pos_weight),
    }

    # 4) 特征重要性：读取 Booster 的 gain，并回溯到原始字段级别
    prep = xgb_pipe.named_steps["prep"]
    model = xgb_pipe.named_steps["model"]
    feature_names = prep.get_feature_names_out()
    booster = model.get_booster()
    score_map = booster.get_score(importance_type="gain")

    feature_gain = []
    for fname, fscore in score_map.items():
        idx = int(fname[1:])
        transformed_name = feature_names[idx]
        feature_gain.append((transformed_name, float(fscore)))
    feature_gain_df = pd.DataFrame(feature_gain, columns=["transformed_feature", "gain"]).sort_values("gain", ascending=False)

    def recover_origin_name(transformed: str) -> str:
        if transformed.startswith("cat__"):
            after = transformed.replace("cat__", "", 1)
            for origin in categorical_features:
                if after.startswith(origin + "_"):
                    return origin
            return after.split("_")[0]
        if transformed.startswith("num__"):
            return transformed.replace("num__", "", 1)
        return transformed

    if not feature_gain_df.empty:
        feature_gain_df["origin_feature"] = feature_gain_df["transformed_feature"].map(recover_origin_name)
        agg_importance = (
            feature_gain_df.groupby("origin_feature", as_index=False)["gain"]
            .sum()
            .sort_values("gain", ascending=False)
        )
    else:
        agg_importance = pd.DataFrame(columns=["origin_feature", "gain"])

    # 5) 促销效果统计检验：同大类+同规格分组下做双样本 T 检验
    test_df = d.dropna(subset=[col_big, col_spec, col_sales, col_promo]).copy()
    test_df[col_promo] = test_df[col_promo].astype(int)

    group_mask = (
        test_df.groupby([col_big, col_spec])[col_promo]
        .transform(lambda x: x.nunique() == 2)
        .astype(bool)
    )
    matched_df = test_df[group_mask].copy()

    promo_sales = matched_df.loc[matched_df[col_promo] == 1, col_sales]
    nonpromo_sales = matched_df.loc[matched_df[col_promo] == 0, col_sales]

    t_stat, p_value = ttest_ind(promo_sales, nonpromo_sales, equal_var=False, nan_policy="omit")

    # 计算效应量 Cohen's d，辅助解释“显著但是否有业务意义”
    mean_promo = float(np.nanmean(promo_sales))
    mean_nonpromo = float(np.nanmean(nonpromo_sales))
    std_promo = float(np.nanstd(promo_sales, ddof=1))
    std_nonpromo = float(np.nanstd(nonpromo_sales, ddof=1))
    n1, n0 = len(promo_sales), len(nonpromo_sales)
    pooled_std = np.sqrt(((n1 - 1) * std_promo**2 + (n0 - 1) * std_nonpromo**2) / max(n1 + n0 - 2, 1))
    cohen_d = float((mean_promo - mean_nonpromo) / pooled_std) if pooled_std > 0 else np.nan

    # 6) 逻辑回归：量化促销对“高销售金额”出现概率的贡献
    median_sales = matched_df[col_sales].median()
    matched_df["high_sales"] = (matched_df[col_sales] > median_sales).astype(int)

    lr_X = matched_df[[col_promo, col_big, col_spec, col_price, col_qty, col_customer]].copy()
    lr_X[col_price] = clean_numeric(lr_X[col_price])
    lr_X[col_qty] = clean_numeric(lr_X[col_qty])
    lr_X[col_customer] = clean_numeric(lr_X[col_customer])
    lr_y = matched_df["high_sales"]

    lr_cat = [col_big, col_spec]
    lr_num = [col_promo, col_price, col_qty, col_customer]
    lr_pre = ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                lr_cat,
            ),
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                lr_num,
            ),
        ]
    )
    lr = LogisticRegression(max_iter=2000, random_state=42)
    lr_pipe = Pipeline(steps=[("prep", lr_pre), ("model", lr)])
    lr_pipe.fit(lr_X, lr_y)

    lr_feature_names = lr_pipe.named_steps["prep"].get_feature_names_out()
    lr_coef = lr_pipe.named_steps["model"].coef_[0]
    coef_df = pd.DataFrame({"feature": lr_feature_names, "coef": lr_coef})
    promo_coef_row = coef_df[coef_df["feature"] == f"num__{col_promo}"]
    promo_coef = float(promo_coef_row["coef"].iloc[0]) if not promo_coef_row.empty else np.nan
    promo_or = float(np.exp(promo_coef)) if np.isfinite(promo_coef) else np.nan
    uplift_rate_pct = float((promo_or - 1) * 100) if np.isfinite(promo_or) else np.nan

    # 7) 可视化：促销与非促销销售金额差异
    sns.set_theme(style="whitegrid")
    # seaborn 主题可能覆盖字体配置，这里再次设置中文字体
    configure_chinese_font()
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=matched_df, x=col_promo, y=col_sales)
    plt.xticks([0, 1], ["非促销", "促销"])
    plt.title("促销与非促销商品销售金额箱线图")
    plt.xlabel("是否促销")
    plt.ylabel("销售金额")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "sales_boxplot.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    bar_data = matched_df.groupby(col_promo, as_index=False)[col_sales].mean()
    bar_data[col_promo] = bar_data[col_promo].map({0: "非促销", 1: "促销"})
    sns.barplot(data=bar_data, x=col_promo, y=col_sales)
    plt.title("促销与非促销商品平均销售金额对比")
    plt.xlabel("是否促销")
    plt.ylabel("平均销售金额")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "sales_barplot_mean.png", dpi=150)
    plt.close()

    # 8) 导出分析结果与图表
    agg_importance.to_csv(OUT_DIR / "xgb_feature_importance_agg.csv", index=False, encoding="utf-8-sig")
    feature_gain_df.to_csv(OUT_DIR / "xgb_feature_importance_detail.csv", index=False, encoding="utf-8-sig")

    summary = {
        "data_shape": list(df.shape),
        "resolved_columns": {
            "大类名称": col_big,
            "小类名称": col_small,
            "商品类型": col_type,
            "商品单价": col_price,
            "销售数量": col_qty,
            "客单量": col_customer,
            "是否促销": col_promo,
            "销售金额": col_sales,
            "规格": col_spec,
        },
        "xgboost_metrics": metrics,
        "t_test": {
            "matched_sample_size": int(len(matched_df)),
            "promo_n": int(n1),
            "nonpromo_n": int(n0),
            "promo_mean_sales": mean_promo,
            "nonpromo_mean_sales": mean_nonpromo,
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "cohen_d": cohen_d,
        },
        "logistic_regression_uplift": {
            "high_sales_threshold_median": float(median_sales),
            "promotion_coef": promo_coef,
            "promotion_odds_ratio": promo_or,
            "promotion_contribution_rate_pct": uplift_rate_pct,
        },
    }

    with open(OUT_DIR / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
