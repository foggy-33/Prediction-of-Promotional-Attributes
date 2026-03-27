import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import warnings

warnings.filterwarnings('ignore')

# 中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False

data_path = r"D:\大数据分析与挖掘\大作业\胖东来销售数据.xlsx"
output_path = r'D:\88胖东来销售数据_清洗后.xlsx'
output_csv_path = r'D:\88胖东来销售数据_清洗后.csv'

print(f"原始数据路径: {data_path}")
print(f"清洗后数据: {output_path}")
print(f"清洗后数据: {output_csv_path}")

# 一、数据基础探查
print("数据基础探查")

# 读取数据
df = pd.read_excel(data_path, sheet_name='胖东来的销售数据')

print(f"\n数据集整体规模:")
print(f"总行数: {df.shape[0]}")
print(f"总列数: {df.shape[1]}")

print(f"\n字段类型与分布:")
for col in df.columns:
    dtype = df[col].dtype
    unique_count = df[col].nunique()
    print(f"{col}: {dtype}, 唯一值数量: {unique_count}")

print(f"\n缺失值排查:")
missing_stats = df.isnull().sum()
missing_percent = (missing_stats / len(df)) * 100
missing_df = pd.DataFrame({'缺失数量': missing_stats, '缺失占比(%)': missing_percent})
print(missing_df[missing_df['缺失数量'] > 0])

print(f"\n重复样本检查:")
duplicate_count = df.duplicated().sum()
print(f"完全重复记录数: {duplicate_count}")

# 二、缺失值处理
print("缺失值处理")

# 关键字段列表
key_fields = ['商品编码', '大类名称', '销售金额', '是否促销', '销售数量', '商品单价']

print("\n关键字段缺失处理:")
initial_count = len(df)
for field in key_fields:
    if field in df.columns:
        missing_count = df[field].isnull().sum()
        if missing_count > 0:
            print(f"   - {field}: 删除 {missing_count} 条缺失记录")
            df = df[df[field].notna()]

print(f"删除后剩余记录数: {len(df)}, 删除 {initial_count - len(df)} 条")

# 非关键字段众数填充（包括规格型号）
print("\n非关键字段缺失处理:")
non_key_fields = ['单位', '规格型号']
for field in non_key_fields:
    if field in df.columns:
        missing_count = df[field].isnull().sum()
        if missing_count > 0:
            mode_val = df[field].mode()[0] if len(df[field].mode()) > 0 else '未知'
            df[field] = df[field].fillna(mode_val)
            print(f"{field}: 用 '{mode_val}' 填充 {missing_count} 条缺失记录")

# 多处缺失样本删除
print("\n少量缺失样本处理:")
non_key_missing = df[non_key_fields].isnull().sum(axis=1)
multi_missing = df[non_key_missing >= 2]
if len(multi_missing) > 0:
    df = df[non_key_missing < 2]
    print(f"删除存在多处缺失的记录 {len(multi_missing)} 条")

# 三、异常值修正
print("异常值修正")

# 分类字段异常修正
print("\n分类字段异常修正:")

# 修正商品类型
if '商品类型' in df.columns:
    # 检查并修正异常值
    df['商品类型'] = df['商品类型'].astype(str)
    invalid_types = ~df['商品类型'].isin(['一般商品', '生鲜', '联营商品'])
    invalid_count = invalid_types.sum()
    if invalid_count > 0:
        df.loc[invalid_types, '商品类型'] = '一般商品'
        print(f"商品类型: 修正 {invalid_count} 条异常记录为 '一般商品'")

# 修正是否促销字段
if '是否促销' in df.columns:
    df['是否促销'] = df['是否促销'].astype(str)
    # 将非"是"/"否"的值标准化
    df.loc[df['是否促销'].str.contains('是|yes|1|Y|True', case=False, na=False), '是否促销'] = '是'
    df.loc[df['是否促销'].str.contains('否|no|0|N|False', case=False, na=False), '是否促销'] = '否'
    df.loc[~df['是否促销'].isin(['是', '否']), '是否促销'] = '否'
    print(f"是否促销: 完成标准化")

# 统一单位字段
if '单位' in df.columns:
    unit_mapping = {
        '代': '袋', 'd袋': '袋', 'd': '袋',
        'Kg': '千克', 'kg': '千克', 'KG': '千克',
        'g': '克', 'ml': '毫升', 'L': '升',
        '组': '组', '包': '包', '瓶': '瓶', '盒': '盒',
        '听': '听', '罐': '罐', '个': '个', '条': '条',
        '支': '支', '块': '块', '只': '只', '碗': '碗',
        '桶': '桶', '筒': '筒', '根': '根', '把': '把',
        '提': '提', '卷': '卷', '袋': '袋'
    }
    df['单位'] = df['单位'].replace(unit_mapping)
    print(f"单位字段: 完成统一修正")

# 统一规格型号字段（去除前后空格，统一格式）
if '规格型号' in df.columns:
    df['规格型号'] = df['规格型号'].astype(str).str.strip()
    # 将空字符串或'nan'填充为'无规格'
    df.loc[df['规格型号'].isin(['nan', 'None', '', ' ']), '规格型号'] = '无规格'
    print(f"规格型号: 完成格式统一（去除空格，空值填充为'无规格'）")

# 数值字段异常修正
print("\n数值字段异常修正:")

# 修正销售金额（重新计算）
print("重新计算销售金额 (销售金额 = 销售数量 × 商品单价)")
df['销售金额'] = df['销售数量'] * df['商品单价']
df['销售金额'] = df['销售金额'].round(2)

# 删除负值
negative_removed = len(df[(df['销售数量'] < 0) | (df['销售金额'] < 0)])
df = df[(df['销售数量'] >= 0) & (df['销售金额'] >= 0)]
print(f"删除负值记录: {negative_removed} 条")

# 删除单价为0的记录
zero_price = len(df[df['商品单价'] <= 0])
df = df[df['商品单价'] > 0]
print(f"删除单价≤0的记录: {zero_price} 条")

# 极端值处理（使用百分位数截断）
for col in ['销售数量', '商品单价', '销售金额']:
    if col in df.columns:
        # 使用99.5和0.5百分位数
        p_low = df[col].quantile(0.005)
        p_high = df[col].quantile(0.995)
        extreme_count = len(df[(df[col] < p_low) | (df[col] > p_high)])
        if extreme_count > 0:
            df[col] = df[col].clip(lower=p_low, upper=p_high)
            print(f"{col}: 截断 {extreme_count} 条极端值 (范围: {p_low:.2f} - {p_high:.2f})")

# 四、特征格式标准化
print("特征格式标准化")

# 分类字段格式统一
print("\n分类字段格式统一:")
categorical_cols = ['大类名称', '小类名称', '商品类型', '单位', '商品编码', '规格型号']
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()
        print(f"{col}: 完成空格清理")

# 数值字段精度统一
print("\n数值字段精度统一:")
numeric_cols = ['销售数量', '销售金额', '商品单价']
for col in numeric_cols:
    if col in df.columns:
        df[col] = df[col].round(2)
        print(f"{col}: 统一保留2位小数")

# 时间字段格式转换
print("\n时间字段格式转换:")
if '销售日期' in df.columns:
    # 转换为datetime格式
    df['销售日期'] = pd.to_datetime(df['销售日期'].astype(str), format='%Y%m%d', errors='coerce')
    # 删除无效日期
    invalid_dates = df['销售日期'].isnull().sum()
    if invalid_dates > 0:
        df = df[df['销售日期'].notna()]
        print(f"   - 删除无效日期记录: {invalid_dates} 条")
    # 只保留日期部分（年月日）
    df['销售日期'] = df['销售日期'].dt.date
    # 衍生字段
    df['销售月份'] = pd.to_datetime(df['销售日期']).dt.to_period('M').astype(str)
    df['销售季度'] = pd.to_datetime(df['销售日期']).dt.quarter
    df['销售年份'] = pd.to_datetime(df['销售日期']).dt.year
    print(f"销售日期: 已转换为日期格式（仅年月日）")
    print(f"衍生字段: 销售月份、销售季度、销售年份")

# 五、特征编码
print("特征编码")

# 二分类/有序分类特征编码
print("\n二分类/有序分类特征编码:")
label_mappings = {}

if '是否促销' in df.columns:
    # 使用0/1编码
    df['是否促销_编码'] = df['是否促销'].map({'是': 1, '否': 0})
    label_mappings['是否促销'] = {'是': 1, '否': 0}
    print(f"是否促销")

if '商品类型' in df.columns:
    type_mapping = {'一般商品': 0, '生鲜': 1, '联营商品': 2}
    df['商品类型_编码'] = df['商品类型'].map(type_mapping)
    label_mappings['商品类型'] = type_mapping
    print(f"商品类型")

# 无序多分类特征编码（保留所有大类）
print("\n无序多分类特征编码:")
if '大类名称' in df.columns:
    # 获取所有大类名称
    all_categories = df['大类名称'].unique()
    print(f"所有大类名称: {sorted(all_categories)}")
    print(f"共有 {len(all_categories)} 个大类")

    # 使用drop_first=False保留所有类别
    dummies = pd.get_dummies(df['大类名称'], prefix='大类', drop_first=False)
    df = pd.concat([df, dummies], axis=1)
    print(f"大类名称: 生成 {len(dummies.columns)} 个独热编码列（包含所有15个大类）")

    # 验证是否包含所有大类
    expected_cols = [f'大类_{cat}' for cat in all_categories]
    missing_cols = set(expected_cols) - set(dummies.columns)
    if missing_cols:
        print(f"缺少以下大类的编码: {missing_cols}")
    else:
        print(f"所有15个大类均已编码")

# 六、特征衍生
print("特征衍生")

# 业务衍生特征
print("\n业务衍生特征:")

# 客单量（平均成交价格）
df['客单量'] = (df['销售金额'] / df['销售数量']).round(2)
# 处理无穷值
df['客单量'] = df['客单量'].replace([np.inf, -np.inf], np.nan)
df['客单量'] = df['客单量'].fillna(df['商品单价'])
print(f"客单量计算完成")

# 月度销量占比
if '销售月份' in df.columns and '大类名称' in df.columns:
    monthly_sales = df.groupby(['销售月份', '大类名称'])['销售数量'].sum().reset_index()
    monthly_sales.columns = ['销售月份', '大类名称', '大类月度总销量']
    df = df.merge(monthly_sales, on=['销售月份', '大类名称'], how='left')
    df['月度销量占比'] = (df['销售数量'] / df['大类月度总销量']).round(4)
    df['月度销量占比'] = df['月度销量占比'].fillna(0)
    print(f"月度销量占比")

# 促销力度（0/1标识）
if '是否促销' in df.columns:
    df['促销力度'] = df['是否促销'].map({'是': 1, '否': 0})
    print(f"促销力度标识完成")

# 统计衍生特征
print("\n统计衍生特征:")

# 大类总销量和总销售额
class_sales = df.groupby('大类名称')['销售数量'].sum().reset_index()
class_sales.columns = ['大类名称', '大类总销量']
df = df.merge(class_sales, on='大类名称', how='left')

class_revenue = df.groupby('大类名称')['销售金额'].sum().reset_index()
class_revenue.columns = ['大类名称', '大类总销售额']
df = df.merge(class_revenue, on='大类名称', how='left')
print(f"大类总销量、大类总销售额计算完成")

# 小类总销量和总销售额
if '小类名称' in df.columns:
    subcategory_sales = df.groupby('小类名称')['销售数量'].sum().reset_index()
    subcategory_sales.columns = ['小类名称', '小类总销量']
    df = df.merge(subcategory_sales, on='小类名称', how='left')

    subcategory_revenue = df.groupby('小类名称')['销售金额'].sum().reset_index()
    subcategory_revenue.columns = ['小类名称', '小类总销售额']
    df = df.merge(subcategory_revenue, on='小类名称', how='left')
    print(f"小类总销量、小类总销售额计算完成")

# 价格区间标签
df['价格区间'] = pd.cut(df['商品单价'],
                        bins=[0, 10, 50, float('inf')],
                        labels=['低价', '中价', '高价'])
print(f"价格区间标签: 低价(<10), 中价(10-50), 高价(>50)")

# 七、数据离散化
print("数据离散化")

# 销售金额离散化
print("\n销售金额离散化:")
# 使用业务阈值划分，直接生成目标变量
df['目标变量'] = pd.cut(df['销售金额'],
                        bins=[0, 10, 50, 200, float('inf')],
                        labels=[0, 1, 2, 3])
print(f"各档次分布:")
print(df['目标变量'].value_counts().sort_index())

# 八、预处理可视化
print("预处理可视化")
vis_path = r'D:\88预处理可视化.png'
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 缺失值处理前后对比
ax = axes[0, 0]
missing_before = missing_df[missing_df['缺失数量'] > 0]
if len(missing_before) > 0:
    bars = ax.bar(missing_before.index, missing_before['缺失数量'], color='red', alpha=0.7)
    ax.set_title('处理前缺失值分布')
    ax.set_ylabel('缺失数量')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
else:
    ax.text(0.5, 0.5, '无缺失值', ha='center', va='center', transform=ax.transAxes)

# 清洗后核心字段分布即销售金额
ax = axes[0, 1]
sales_amount_filtered = df[df['销售金额'] <= df['销售金额'].quantile(0.99)]
ax.hist(sales_amount_filtered['销售金额'], bins=50, color='blue', alpha=0.7, edgecolor='black')
ax.set_title('清洗后销售金额分布(99%分位数内)')
ax.set_xlabel('销售金额')
ax.set_ylabel('频次')
ax.set_yscale('log')

# 清洗后核心字段分布即商品单价
ax = axes[0, 2]
price_filtered = df[df['商品单价'] <= df['商品单价'].quantile(0.99)]
ax.hist(price_filtered['商品单价'], bins=50, color='green', alpha=0.7, edgecolor='black')
ax.set_title('清洗后商品单价分布(99%分位数内)')
ax.set_xlabel('商品单价')
ax.set_ylabel('频次')
ax.set_yscale('log')

# 核心字段箱线图
ax = axes[1, 0]
plot_data = df[['销售数量', '商品单价', '销售金额']].copy()
for col in plot_data.columns:
    plot_data[col] = plot_data[col].clip(lower=plot_data[col].quantile(0.01),
                                         upper=plot_data[col].quantile(0.99))
plot_data.boxplot(ax=ax)
ax.set_title('核心字段箱线图(去除极端值)')
ax.set_ylabel('数值')

# 是否促销分布
ax = axes[1, 1]
promo_counts = df['是否促销'].value_counts()
colors = ['#ff9999', '#66b3ff']
patches, texts, autotexts = ax.pie(promo_counts, autopct='%1.1f%%', colors=colors, startangle=90)
ax.set_title('促销商品占比')
ax.legend(patches, promo_counts.index, loc='best')

# 月度销量趋势
if '销售月份' in df.columns:
    ax = axes[1, 2]
    monthly_trend = df.groupby('销售月份')['销售金额'].sum().reset_index()
    monthly_trend = monthly_trend.sort_values('销售月份')
    ax.plot(range(len(monthly_trend)), monthly_trend['销售金额'], marker='o', linewidth=2, markersize=8)
    ax.set_title('月度销售金额趋势')
    ax.set_xlabel('月份')
    ax.set_ylabel('销售金额')
    ax.set_xticks(range(len(monthly_trend)))
    ax.set_xticklabels(monthly_trend['销售月份'], rotation=45, ha='right')

fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))

# 客单量分布
ax = axes2[0]
avg_price_filtered = df[(df['客单量'] > 0) & (df['客单量'] <= df['客单量'].quantile(0.99))]
if len(avg_price_filtered) > 0:
    ax.hist(avg_price_filtered['客单量'], bins=50, color='purple', alpha=0.7, edgecolor='black')
else:
    ax.hist(df['客单量'].clip(upper=df['客单量'].quantile(0.99)), bins=50, color='purple', alpha=0.7, edgecolor='black')
ax.set_title('客单量分布(99%分位数内)')
ax.set_xlabel('客单量')
ax.set_ylabel('频次')

# 特征相关性热力图
ax = axes2[1]
numeric_cols_for_corr = ['销售数量', '销售金额', '商品单价', '客单量', '月度销量占比', '促销力度']
available_cols = [col for col in numeric_cols_for_corr if col in df.columns and df[col].notna().all()]
if len(available_cols) >= 2:
    corr_matrix = df[available_cols].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdYlBu_r', center=0, ax=ax, square=True)
    ax.set_title('特征相关性热力图')
else:
    ax.text(0.5, 0.5, '可用特征不足', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('特征相关性热力图')

plt.tight_layout()
plt.savefig(vis_path, dpi=150, bbox_inches='tight')
print(f"\n可视化图表已保存到: {vis_path}")
plt.show()

output_cols = ['顾客编号', '商品编码', '规格型号', '大类名称', '小类名称', '商品类型', '单位',
               '销售数量', '商品单价', '销售金额', '是否促销', '是否促销_编码', '销售日期',
               '销售月份', '销售季度', '销售年份', '客单量', '月度销量占比',
               '促销力度', '价格区间', '目标变量', '大类总销量', '大类总销售额',
               '小类总销量', '小类总销售额']

# 添加独热编码列
onehot_cols = [col for col in df.columns if col.startswith('大类_')]
output_cols.extend(onehot_cols)

output_cols = [col for col in output_cols if col in df.columns]

df_clean = df[output_cols].copy()

df_clean.to_excel(output_path, index=False)
print(f"Excel格式已保存到: {output_path}")

df_clean.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
print(f"CSV格式已保存到: {output_csv_path}")

print(f"\n清洗后数据共 {len(df_clean)} 行, {len(df_clean.columns)} 列")
print(f"独热编码列数: {len(onehot_cols)} 列（包含所有15个大类）")