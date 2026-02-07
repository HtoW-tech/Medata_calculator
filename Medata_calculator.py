#!/usr/bin/env python3
"""
轻量级数据统计检验软件 - 命令行版本
支持单样本和两样本统计检验，自动进行正态性检验并选择合适的方法
"""

import pandas as pd
import numpy as np
import scipy.stats as stats
from scipy.stats import shapiro, levene, ttest_1samp, wilcoxon, ttest_ind, ttest_rel, mannwhitneyu
import matplotlib.pyplot as plt
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 回归分析相关库
# 基础机器学习库
try:
    from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.feature_selection import RFE
    from sklearn.linear_model import HuberRegressor, RANSACRegressor
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️  警告: 部分回归分析功能需要scikit-learn库，请使用 'pip install scikit-learn' 安装")

# 优化库
try:
    from scipy.optimize import curve_fit
    SCIPY_OPTIMIZE_AVAILABLE = True
except ImportError:
    SCIPY_OPTIMIZE_AVAILABLE = False
    print("⚠️  警告: 非线性回归功能需要scipy.optimize，请确保scipy库已安装")

# 统计模型库
try:
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.formula.api import ols
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("⚠️  警告: 部分回归分析功能需要statsmodels库，请使用 'pip install statsmodels' 安装")


def check_normality(data, alpha=0.05):
    """正态性检验函数"""
    if len(data) < 3:
        return False, None, "数据量过少，无法进行正态性检验"
    
    stat, p_value = shapiro(data)
    is_normal = p_value > alpha
    return is_normal, p_value, stat


def check_variance_homogeneity(data1, data2, alpha=0.05):
    """方差齐性检验函数"""
    if len(data1) < 2 or len(data2) < 2:
        return False, None, "数据量过少，无法进行方差齐性检验"
    
    stat, p_value = levene(data1, data2)
    is_homogeneous = p_value > alpha
    return is_homogeneous, p_value, stat


def perform_one_sample_test(data, test_mean, alpha=0.05):
    """单样本检验函数"""
    results = {}
    
    # 正态性检验
    is_normal, p_normality, stat_normality = check_normality(data, alpha)
    results['normality_test'] = {
        'is_normal': is_normal,
        'p_value': p_normality,
        'statistic': stat_normality
    }
    
    # 根据正态性结果选择检验方法
    if is_normal:
        # 单样本t检验
        t_stat, p_value = ttest_1samp(data, test_mean)
        results['test_type'] = '单样本t检验'
        results['statistic'] = t_stat
        results['p_value'] = p_value
        results['test_used'] = 'parametric'
    else:
        # 单样本Wilcoxon检验
        try:
            stat, p_value = wilcoxon(np.array(data) - test_mean)
            results['test_type'] = '单样本Wilcoxon检验'
            results['statistic'] = stat
            results['p_value'] = p_value
            results['test_used'] = 'nonparametric'
        except ValueError as e:
            results['error'] = f"Wilcoxon检验错误: {str(e)}"
            return results
    
    results['significant'] = results['p_value'] < alpha
    return results


def perform_two_sample_test(data1, data2, alpha=0.05, paired=False):
    """两样本检验函数"""
    results = {}
    
    if paired:
        # 配对样本检验
        differences = np.array(data1) - np.array(data2)
        is_normal, p_normality, stat_normality = check_normality(differences, alpha)
        results['normality_test'] = {
            'is_normal': is_normal,
            'p_value': p_normality,
            'statistic': stat_normality
        }
        
        if is_normal:
            # 配对t检验
            t_stat, p_value = ttest_rel(data1, data2)
            results['test_type'] = '配对t检验'
            results['statistic'] = t_stat
            results['test_used'] = 'parametric'
        else:
            # Wilcoxon符号秩检验
            try:
                stat, p_value = wilcoxon(data1, data2)
                results['test_type'] = 'Wilcoxon符号秩检验'
                results['statistic'] = stat
                results['test_used'] = 'nonparametric'
            except ValueError as e:
                results['error'] = f"Wilcoxon检验错误: {str(e)}"
                return results
    else:
        # 独立样本检验
        # 分别检验两组数据的正态性
        is_normal1, p_norm1, stat_norm1 = check_normality(data1, alpha)
        is_normal2, p_norm2, stat_norm2 = check_normality(data2, alpha)
        
        results['normality_test'] = {
            'group1_normal': is_normal1,
            'group1_p_value': p_norm1,
            'group2_normal': is_normal2,
            'group2_p_value': p_norm2
        }
        
        if is_normal1 and is_normal2:
            # 方差齐性检验
            is_homogeneous, p_var, stat_var = check_variance_homogeneity(data1, data2, alpha)
            results['variance_test'] = {
                'is_homogeneous': is_homogeneous,
                'p_value': p_var,
                'statistic': stat_var
            }
            
            if is_homogeneous:
                # 独立样本t检验
                t_stat, p_value = ttest_ind(data1, data2, equal_var=True)
                results['test_type'] = '独立样本t检验'
                results['statistic'] = t_stat
                results['test_used'] = 'parametric'
            else:
                # Welch's t检验
                t_stat, p_value = ttest_ind(data1, data2, equal_var=False)
                results['test_type'] = 'Welch方差分析'
                results['statistic'] = t_stat
                results['test_used'] = 'parametric'
        else:
            # Mann-Whitney U检验
            try:
                u_stat, p_value = mannwhitneyu(data1, data2, alternative='two-sided')
                results['test_type'] = 'Mann-Whitney U检验'
                results['statistic'] = u_stat
                results['test_used'] = 'nonparametric'
            except ValueError as e:
                results['error'] = f"Mann-Whitney U检验错误: {str(e)}"
                return results
    
    results['p_value'] = p_value
    results['significant'] = p_value < alpha
    return results


def print_test_results(results, data_name, alpha=0.05):
    """打印检验结果"""
    print(f"\n{'='*60}")
    print(f"统计检验结果 - {data_name}")
    print('='*60)
    
    if 'error' in results:
        print(f"❌ 检验错误: {results['error']}")
        return
    
    # 打印检验方法
    print(f"📊 使用的检验方法: {results.get('test_type', '未知')}")
    print(f"📈 检验统计量: {results.get('statistic', 'N/A'):.4f}")
    print(f"📉 P值: {results.get('p_value', 'N/A'):.4f}")
    
    # 显著性结果
    p_value = results.get('p_value', 1.0)
    if p_value < alpha:
        print(f"✅ 在α={alpha}水平下，结果显著 (p < {alpha})")
    else:
        print(f"❌ 在α={alpha}水平下，结果不显著 (p >= {alpha})")
    
    # 打印详细结果
    if 'test_used' in results:
        print(f"📋 检验类型: {'参数检验' if results['test_used'] == 'parametric' else '非参数检验'}")


def plot_distribution(data, title, save_path=None):
    """绘制数据分布图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # 直方图
    axes[0].hist(data, bins=20, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('数值')
    axes[0].set_ylabel('频数')
    axes[0].set_title(f'{title} - 直方图')
    axes[0].grid(True, alpha=0.3)
    
    # Q-Q图
    stats.probplot(data, dist="norm", plot=axes[1])
    axes[1].set_title(f'{title} - Q-Q图')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📁 图表已保存至: {save_path}")
    plt.show()


def load_data_from_file(file_path, column=None):
    """从文件加载数据"""
    file_path = Path(file_path)
    
    if not file_path.exists():
        print(f"❌ 文件不存在: {file_path}")
        return None
    
    try:
        if file_path.suffix == '.csv':
            df = pd.read_csv(file_path)
        elif file_path.suffix in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        else:
            # 尝试读取文本文件
            df = pd.read_csv(file_path, sep=None, engine='python')
    except Exception as e:
        print(f"❌ 文件读取错误: {e}")
        return None
    
    print(f"✅ 文件加载成功: {file_path.name}")
    print(f"📊 数据维度: {df.shape[0]} 行 × {df.shape[1]} 列")
    print("\n列名:")
    for i, col in enumerate(df.columns):
        print(f"  [{i}] {col}")
    
    if column is None:
        # 让用户选择列
        while True:
            try:
                col_index = int(input("\n请选择数据列编号: "))
                if 0 <= col_index < len(df.columns):
                    selected_col = df.columns[col_index]
                    break
                else:
                    print("❌ 编号无效，请重新输入")
            except ValueError:
                print("❌ 请输入有效的数字编号")
    else:
        selected_col = column
    
    data = df[selected_col].dropna().astype(float).tolist()
    print(f"✅ 成功加载 {len(data)} 个数据点")
    return data


def one_sample_test_cli():
    """单样本检验命令行界面"""
    print("\n" + "="*60)
    print("单样本检验")
    print("="*60)
    
    # 数据输入方式选择
    while True:
        input_method = input("\n选择数据输入方式:\n1. 手动输入\n2. 从文件加载\n请选择 (1/2): ")
        if input_method in ['1', '2']:
            break
        else:
            print("❌ 无效选项，请输入1或2")
    
    # 数据输入
    if input_method == '1':
        print("\n请输入数据（每行一个数值，输入空行结束）:")
        data = []
        while True:
            line = input("> ")
            if not line:
                if len(data) >= 2:
                    break
                else:
                    print("❌ 至少需要2个数据点，请继续输入")
                    continue
            try:
                data.append(float(line))
            except ValueError:
                print("❌ 请输入有效的数字")
    else:
        while True:
            file_path = input("请输入数据文件路径: ")
            data = load_data_from_file(file_path)
            if data is not None:
                break
            else:
                print("❌ 文件加载失败，请重新输入文件路径")
    
    # 检验均值
    while True:
        try:
            test_mean = float(input("请输入检验均值: "))
            break
        except ValueError:
            print("❌ 请输入有效的数字")
    
    # 显著性水平
    while True:
        alpha_input = input("请输入显著性水平α (默认0.05): ") or "0.05"
        try:
            alpha = float(alpha_input)
            if 0 < alpha < 1:
                break
            else:
                print("❌ 显著性水平必须在0和1之间")
        except ValueError:
            print("❌ 请输入有效的数字")
    
    # 显示数据统计信息
    print(f"\n📊 数据摘要:")
    print(f"   样本量: {len(data)}")
    print(f"   均值: {np.mean(data):.4f}")
    print(f"   标准差: {np.std(data, ddof=1):.4f}")
    print(f"   检验均值: {test_mean}")
    
    # 执行检验
    print("\n🔬 正在执行统计检验...")
    results = perform_one_sample_test(data, test_mean, alpha)
    
    # 显示结果
    print_test_results(results, f"单样本检验 (μ={test_mean})", alpha)
    
    # 显示正态性检验结果
    norm_test = results.get('normality_test', {})
    if norm_test:
        print(f"\n📈 正态性检验:")
        print(f"   Shapiro-Wilk统计量: {norm_test.get('statistic', 'N/A'):.4f}")
        print(f"   P值: {norm_test.get('p_value', 'N/A'):.4f}")
        print(f"   结论: {'符合正态分布' if norm_test.get('is_normal') else '不符合正态分布'}")
    
    # 绘制图表
    plot_option = input("\n是否绘制数据分布图? (y/n): ")
    if plot_option.lower() == 'y':
        plot_distribution(data, "单样本数据")


def two_sample_test_cli():
    """两样本检验命令行界面"""
    print("\n" + "="*60)
    print("两样本检验")
    print("="*60)
    
    # 选择检验类型
    while True:
        test_type = input("\n选择检验类型:\n1. 独立样本\n2. 配对样本\n请选择 (1/2): ")
        if test_type in ['1', '2']:
            paired = (test_type == '2')
            break
        else:
            print("❌ 无效选项，请输入1或2")
    
    # 第一组数据输入
    print(f"\n{'第一组' if not paired else '前测'}数据:")
    while True:
        input_method1 = input("选择数据输入方式:\n1. 手动输入\n2. 从文件加载\n请选择 (1/2): ")
        if input_method1 in ['1', '2']:
            break
        else:
            print("❌ 无效选项，请输入1或2")
    
    if input_method1 == '1':
        print(f"\n请输入{'第一组' if not paired else '前测'}数据（每行一个数值，输入空行结束）:")
        data1 = []
        while True:
            line = input("> ")
            if not line:
                if len(data1) >= 2:
                    break
                else:
                    print("❌ 至少需要2个数据点，请继续输入")
                    continue
            try:
                data1.append(float(line))
            except ValueError:
                print("❌ 请输入有效的数字")
    else:
        while True:
            file_path1 = input(f"请输入{'第一组' if not paired else '前测'}数据文件路径: ")
            data1 = load_data_from_file(file_path1)
            if data1 is not None:
                break
            else:
                print("❌ 文件加载失败，请重新输入文件路径")
    
    # 第二组数据输入
    print(f"\n{'第二组' if not paired else '后测'}数据:")
    while True:
        input_method2 = input("选择数据输入方式:\n1. 手动输入\n2. 从文件加载\n请选择 (1/2): ")
        if input_method2 in ['1', '2']:
            break
        else:
            print("❌ 无效选项，请输入1或2")
    
    if input_method2 == '1':
        print(f"\n请输入{'第二组' if not paired else '后测'}数据（每行一个数值，输入空行结束）:")
        data2 = []
        while True:
            line = input("> ")
            if not line:
                if len(data2) >= 2:
                    break
                else:
                    print("❌ 至少需要2个数据点，请继续输入")
                    continue
            try:
                data2.append(float(line))
            except ValueError:
                print("❌ 请输入有效的数字")
    else:
        while True:
            file_path2 = input(f"请输入{'第二组' if not paired else '后测'}数据文件路径: ")
            data2 = load_data_from_file(file_path2)
            if data2 is not None:
                break
            else:
                print("❌ 文件加载失败，请重新输入文件路径")
    
    # 显著性水平
    while True:
        alpha_input = input("请输入显著性水平α (默认0.05): ") or "0.05"
        try:
            alpha = float(alpha_input)
            if 0 < alpha < 1:
                break
            else:
                print("❌ 显著性水平必须在0和1之间")
        except ValueError:
            print("❌ 请输入有效的数字")
    
    # 显示数据统计信息
    print(f"\n📊 数据摘要:")
    print(f"{'第一组' if not paired else '前测'}数据:")
    print(f"   样本量: {len(data1)}")
    print(f"   均值: {np.mean(data1):.4f}")
    print(f"   标准差: {np.std(data1, ddof=1):.4f}")
    print(f"\n{'第二组' if not paired else '后测'}数据:")
    print(f"   样本量: {len(data2)}")
    print(f"   均值: {np.mean(data2):.4f}")
    print(f"   标准差: {np.std(data2, ddof=1):.4f}")
    
    # 执行检验
    print(f"\n🔬 正在执行{'配对' if paired else '独立'}样本检验...")
    results = perform_two_sample_test(data1, data2, alpha, paired)
    
    # 显示结果
    test_name = f"{'配对' if paired else '独立'}样本检验"
    print_test_results(results, test_name, alpha)
    
    # 显示详细检验结果
    norm_test = results.get('normality_test', {})
    if norm_test:
        if paired:
            print(f"\n📈 差值正态性检验:")
            print(f"   Shapiro-Wilk统计量: {norm_test.get('statistic', 'N/A'):.4f}")
            print(f"   P值: {norm_test.get('p_value', 'N/A'):.4f}")
            print(f"   结论: {'差值符合正态分布' if norm_test.get('is_normal') else '差值不符合正态分布'}")
        else:
            print(f"\n📈 正态性检验:")
            print(f"   第一组: {'符合正态分布' if norm_test.get('group1_normal') else '不符合正态分布'} (p={norm_test.get('group1_p_value', 'N/A'):.4f})")
            print(f"   第二组: {'符合正态分布' if norm_test.get('group2_normal') else '不符合正态分布'} (p={norm_test.get('group2_p_value', 'N/A'):.4f})")
            
            # 方差齐性检验
            if norm_test.get('group1_normal') and norm_test.get('group2_normal'):
                var_test = results.get('variance_test', {})
                if var_test:
                    print(f"\n📊 方差齐性检验:")
                    print(f"   Levene统计量: {var_test.get('statistic', 'N/A'):.4f}")
                    print(f"   P值: {var_test.get('p_value', 'N/A'):.4f}")
                    print(f"   结论: {'方差齐' if var_test.get('is_homogeneous') else '方差不齐'}")


# =============================================================================
# 回归分析模块
# =============================================================================

def check_regression_assumptions(X, y, alpha=0.05):
    """检验回归分析的四大假设"""
    results = {}
    
    # 确保X是二维数组
    X = np.array(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    
    if not STATSMODELS_AVAILABLE:
        print("⚠️  无法进行回归假设检验，需要安装statsmodels库")
        return results
    
    # 1. 线性性检验
    print("\n📊 线性性检验...")
    # 使用残差与预测值的散点图检验线性性
    
    # 2. 独立性检验（Durbin-Watson检验）
    X_with_const = sm.add_constant(X)
    model = sm.OLS(y, X_with_const).fit()
    dw_stat = sm.stats.stattools.durbin_watson(model.resid)
    results['durbin_watson'] = dw_stat
    print(f"   Durbin-Watson统计量: {dw_stat:.4f}")
    print(f"   结论: {'残差独立' if 1.5 < dw_stat < 2.5 else '可能存在自相关'}")
    
    # 3. 正态性检验（残差的正态性）
    print("\n📈 残差正态性检验...")
    residuals = model.resid
    is_normal, p_normality, stat_normality = check_normality(residuals, alpha)
    results['residual_normality'] = {
        'is_normal': is_normal,
        'p_value': p_normality,
        'statistic': stat_normality
    }
    print(f"   Shapiro-Wilk统计量: {stat_normality:.4f}")
    print(f"   P值: {p_normality:.4f}")
    print(f"   结论: {'残差符合正态分布' if is_normal else '残差不符正态分布'}")
    
    # 4. 方差齐性检验
    print("\n📊 方差齐性检验...")
    # 使用Breusch-Pagan检验
    try:
        bp_test = sm.stats.diagnostic.het_breuschpagan(model.resid, model.model.exog)
        bp_stat, bp_p_value = bp_test[0], bp_test[1]
        results['homoscedasticity'] = {
            'is_homogeneous': bp_p_value > alpha,
            'p_value': bp_p_value,
            'statistic': bp_stat
        }
        print(f"   Breusch-Pagan统计量: {bp_stat:.4f}")
        print(f"   P值: {bp_p_value:.4f}")
        print(f"   结论: {'方差齐性' if bp_p_value > alpha else '方差不齐'}")
    except Exception as e:
        print(f"   ⚠️  方差齐性检验失败: {e}")
    
    return results
    
    # 5. 多重共线性检验
    print("\n🔍 多重共线性检验...")
    if STATSMODELS_AVAILABLE:
        vif_data = []
        for i in range(X.shape[1]):
            vif = variance_inflation_factor(X, i)
            vif_data.append(vif)
        
        results['vif'] = vif_data
        print("   方差膨胀因子(VIF):")
        for i, vif in enumerate(vif_data):
            status = "⚠️ 严重共线性" if vif > 10 else "✅ 正常" if vif < 5 else "⚠️ 中度共线性"
            print(f"     变量{i+1}: {vif:.2f} {status}")
    
    return results


def perform_linear_regression(X, y, method='ols', alpha=0.05):
    """多元线性回归"""
    results = {}
    
    if not SKLEARN_AVAILABLE:
        results['error'] = "scikit-learn库未安装，无法进行线性回归分析"
        return results
    
    # 确保X是二维数组
    X = np.array(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    
    # 数据标准化（不包含截距项）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if method == 'ols':
        # 普通最小二乘法
        if STATSMODELS_AVAILABLE:
            X_with_const = sm.add_constant(X_scaled)
            model = sm.OLS(y, X_with_const).fit()
            results['model'] = model
            results['method'] = 'OLS'
            results['scaler'] = scaler
            # 对于statsmodels，使用包含截距的数据进行预测
            y_pred = model.predict(X_with_const)
        else:
            model = LinearRegression()
            model.fit(X_scaled, y)
            results['model'] = model
            results['method'] = 'OLS (sklearn)'
            results['scaler'] = scaler
            y_pred = model.predict(X_scaled)
    
    elif method == 'ridge':
        # 岭回归
        model = Ridge(alpha=1.0)
        model.fit(X_scaled, y)
        results['model'] = model
        results['method'] = 'Ridge'
        results['scaler'] = scaler
        y_pred = model.predict(X_scaled)
    
    elif method == 'lasso':
        # Lasso回归
        model = Lasso(alpha=0.1)
        model.fit(X_scaled, y)
        results['model'] = model
        results['method'] = 'Lasso'
        results['scaler'] = scaler
        y_pred = model.predict(X_scaled)
    
    elif method == 'robust':
        # 稳健回归
        model = HuberRegressor()
        model.fit(X_scaled, y)
        results['model'] = model
        results['method'] = 'Robust (Huber)'
        results['scaler'] = scaler
        y_pred = model.predict(X_scaled)
    
    # 模型评估
    results['r2'] = r2_score(y, y_pred)
    results['mse'] = mean_squared_error(y, y_pred)
    results['rmse'] = np.sqrt(results['mse'])
    
    return results


def perform_stepwise_regression(X, y, n_features=None):
    """逐步回归"""
    if n_features is None:
        n_features = min(5, X.shape[1])
    
    # 使用递归特征消除
    estimator = LinearRegression()
    selector = RFE(estimator, n_features_to_select=n_features, step=1)
    selector = selector.fit(X, y)
    
    results = {
        'selected_features': selector.support_,
        'feature_ranking': selector.ranking_,
        'n_features': n_features
    }
    
    return results


def perform_logistic_regression(X, y, regression_type='binary', alpha=0.05):
    """Logistic回归"""
    results = {}
    
    if not SKLEARN_AVAILABLE:
        results['error'] = "scikit-learn库未安装，无法进行逻辑回归分析"
        return results
    
    # 确保X是二维数组
    X = np.array(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    
    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if regression_type == 'binary':
        # 二元Logistic回归
        model = LogisticRegression(random_state=42, max_iter=1000)
    elif regression_type == 'multinomial':
        # 多分类Logistic回归
        model = LogisticRegression(multi_class='multinomial', random_state=42, max_iter=1000)
    elif regression_type == 'ordinal':
        # 有序Logistic回归（使用多分类近似）
        model = LogisticRegression(multi_class='multinomial', random_state=42, max_iter=1000)
    
    model.fit(X_scaled, y)
    y_pred = model.predict(X_scaled)
    
    results['model'] = model
    results['scaler'] = scaler
    results['accuracy'] = accuracy_score(y, y_pred)
    results['confusion_matrix'] = confusion_matrix(y, y_pred)
    results['type'] = regression_type
    
    return results


# 非线性回归模型库
NONLINEAR_MODELS = {
    'exponential': lambda x, a, b: a * np.exp(b * x),
    'logarithmic': lambda x, a, b: a + b * np.log(x),
    'power': lambda x, a, b: a * x ** b,
    'polynomial2': lambda x, a, b, c: a + b*x + c*x**2,
    'polynomial3': lambda x, a, b, c, d: a + b*x + c*x**2 + d*x**3,
    'sigmoid': lambda x, a, b, c: a / (1 + np.exp(-b * (x - c))),
    'gaussian': lambda x, a, b, c: a * np.exp(-((x - b) ** 2) / (2 * c ** 2))
}


def perform_nonlinear_regression(X, y, model_name='exponential'):
    """非线性回归"""
    results = {}
    
    if not SCIPY_OPTIMIZE_AVAILABLE or not SKLEARN_AVAILABLE:
        results['error'] = "scipy.optimize或scikit-learn库未安装，无法进行非线性回归分析"
        results['success'] = False
        return results
    
    if model_name not in NONLINEAR_MODELS:
        results['error'] = f"未知模型: {model_name}"
        results['success'] = False
        return results
    
    model_func = NONLINEAR_MODELS[model_name]
    
    try:
        # 确保X是一维数组（非线性回归通常处理单变量）
        X_flat = np.array(X).flatten()
        
        # 拟合非线性模型
        popt, pcov = curve_fit(model_func, X_flat, y)
        y_pred = model_func(X_flat, *popt)
        
        results['parameters'] = popt
        results['covariance'] = pcov
        results['r2'] = r2_score(y, y_pred)
        results['mse'] = mean_squared_error(y, y_pred)
        results['model_name'] = model_name
        results['success'] = True
    
    except Exception as e:
        results['success'] = False
        results['error'] = str(e)
    
    return results


def regression_analysis_cli():
    """回归分析命令行界面"""
    print("\n" + "="*60)
    print("回归分析")
    print("="*60)
    
    # 加载数据
    file_path = input("请输入数据文件路径 (CSV/Excel): ")
    df = load_dataframe_from_file(file_path)
    if df is None:
        return
    
    # 选择因变量和自变量
    print("\n📊 数据列名:")
    for i, col in enumerate(df.columns):
        print(f"  [{i}] {col}")
    
    # 选择因变量
    while True:
        try:
            y_col = int(input("\n请选择因变量列编号: "))
            if 0 <= y_col < len(df.columns):
                y = df.iloc[:, y_col].values
                break
            else:
                print("❌ 编号无效，请重新输入")
        except ValueError:
            print("❌ 请输入有效的数字编号")
    
    # 选择自变量
    X_cols = []
    while True:
        try:
            x_col = input("请选择自变量列编号 (输入空行结束): ")
            if not x_col:
                if len(X_cols) > 0:
                    break
                else:
                    print("❌ 至少选择一个自变量")
                    continue
            
            x_col = int(x_col)
            if 0 <= x_col < len(df.columns) and x_col != y_col:
                X_cols.append(x_col)
                print(f"✅ 已选择: {df.columns[x_col]}")
            else:
                print("❌ 编号无效或与因变量相同，请重新输入")
        except ValueError:
            print("❌ 请输入有效的数字编号")
    
    X = df.iloc[:, X_cols].values
    
    # 选择回归类型
    print("\n🔍 请选择回归类型:")
    print("1. 定量因变量回归")
    print("2. 分类因变量回归")
    
    while True:
        reg_type = input("请选择 (1/2): ")
        if reg_type in ['1', '2']:
            break
        else:
            print("❌ 无效选项，请输入1或2")
    
    if reg_type == '1':
        # 定量因变量回归
        print("\n📈 定量因变量回归方法:")
        print("1. 多元线性回归 (OLS)")
        print("2. 岭回归 (多重共线性处理)")
        print("3. Lasso回归 (变量选择)")
        print("4. 稳健回归 (异常值处理)")
        print("5. 逐步回归 (自动变量筛选)")
        print("6. 非线性回归")
        
        while True:
            method = input("请选择方法 (1-6): ")
            if method in ['1', '2', '3', '4', '5', '6']:
                break
            else:
                print("❌ 无效选项，请输入1-6")
        
        if method == '1':
            # 多元线性回归
            print("\n🔬 执行多元线性回归...")
            results = perform_linear_regression(X, y, 'ols')
            
        elif method == '2':
            # 岭回归
            print("\n🔬 执行岭回归...")
            results = perform_linear_regression(X, y, 'ridge')
            
        elif method == '3':
            # Lasso回归
            print("\n🔬 执行Lasso回归...")
            results = perform_linear_regression(X, y, 'lasso')
            
        elif method == '4':
            # 稳健回归
            print("\n🔬 执行稳健回归...")
            results = perform_linear_regression(X, y, 'robust')
            
        elif method == '5':
            # 逐步回归
            print("\n🔬 执行逐步回归...")
            results = perform_stepwise_regression(X, y)
            
        elif method == '6':
            # 非线性回归
            print("\n🔬 非线性回归模型库:")
            for i, model_name in enumerate(NONLINEAR_MODELS.keys()):
                print(f"  {i+1}. {model_name}")
            
            while True:
                try:
                    model_choice = int(input("请选择模型编号: ")) - 1
                    if 0 <= model_choice < len(NONLINEAR_MODELS):
                        model_name = list(NONLINEAR_MODELS.keys())[model_choice]
                        break
                    else:
                        print("❌ 编号无效，请重新输入")
                except ValueError:
                    print("❌ 请输入有效的数字编号")
            
            results = perform_nonlinear_regression(X, y, model_name)
    
    else:
        # 分类因变量回归
        print("\n📊 分类因变量回归方法:")
        print("1. 二元Logistic回归")
        print("2. 多分类Logistic回归")
        print("3. 有序Logistic回归")
        
        while True:
            method = input("请选择方法 (1-3): ")
            if method in ['1', '2', '3']:
                break
            else:
                print("❌ 无效选项，请输入1-3")
        
        if method == '1':
            results = perform_logistic_regression(X, y, 'binary')
        elif method == '2':
            results = perform_logistic_regression(X, y, 'multinomial')
        elif method == '3':
            results = perform_logistic_regression(X, y, 'ordinal')
    
    # 显示结果
    print_regression_results(results, X, y)


def load_dataframe_from_file(file_path):
    """从文件加载数据框"""
    file_path = Path(file_path)
    
    if not file_path.exists():
        print(f"❌ 文件不存在: {file_path}")
        return None
    
    try:
        if file_path.suffix == '.csv':
            df = pd.read_csv(file_path)
        elif file_path.suffix in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        else:
            df = pd.read_csv(file_path, sep=None, engine='python')
    
    except Exception as e:
        print(f"❌ 文件读取错误: {e}")
        return None
    
    print(f"✅ 文件加载成功: {file_path.name}")
    print(f"📊 数据维度: {df.shape[0]} 行 × {df.shape[1]} 列")
    
    # 处理缺失值
    if df.isnull().sum().sum() > 0:
        print("⚠️  发现缺失值，正在处理...")
        df = df.dropna()
        print(f"📊 处理后数据维度: {df.shape[0]} 行 × {df.shape[1]} 列")
    
    return df


def print_regression_results(results, X, y):
    """打印回归分析结果"""
    print(f"\n{'='*60}")
    print(f"回归分析结果 - {results.get('method', results.get('type', '未知方法'))}")
    print('='*60)
    
    if 'error' in results:
        print(f"❌ 分析错误: {results['error']}")
        return
    
    # 显示基本统计量
    if 'r2' in results:
        print(f"📊 决定系数 R²: {results['r2']:.4f}")
    if 'mse' in results:
        print(f"📊 均方误差 MSE: {results['mse']:.4f}")
    if 'rmse' in results:
        print(f"📊 均方根误差 RMSE: {results['rmse']:.4f}")
    if 'accuracy' in results:
        print(f"📊 准确率: {results['accuracy']:.4f}")
    
    # 显示模型参数
    if 'parameters' in results:
        print(f"\n📈 模型参数:")
        for i, param in enumerate(results['parameters']):
            print(f"   参数{i+1}: {param:.4f}")
    
    # 显示特征选择结果
    if 'selected_features' in results:
        print(f"\n🔍 特征选择结果:")
        print(f"   选择特征数: {results['n_features']}")
        print(f"   特征排名: {results['feature_ranking']}")
    
    # 检验回归假设
    if results.get('method') == 'OLS' and STATSMODELS_AVAILABLE:
        print("\n🔬 回归假设检验:")
        assumptions = check_regression_assumptions(X, y)
        
        # 显示详细的假设检验结果
        if 'durbin_watson' in assumptions:
            dw = assumptions['durbin_watson']
            print(f"\n📊 独立性检验 (Durbin-Watson): {dw:.4f}")
            print(f"   结论: {'残差独立' if 1.5 < dw < 2.5 else '可能存在自相关'}")
        
        if 'residual_normality' in assumptions:
            norm = assumptions['residual_normality']
            print(f"\n📈 正态性检验 (Shapiro-Wilk):")
            print(f"   统计量: {norm['statistic']:.4f}, P值: {norm['p_value']:.4f}")
            print(f"   结论: {'残差符合正态分布' if norm['is_normal'] else '残差不符正态分布'}")
        
        if 'homoscedasticity' in assumptions:
            homo = assumptions['homoscedasticity']
            print(f"\n📊 方差齐性检验 (Breusch-Pagan):")
            print(f"   统计量: {homo['statistic']:.4f}, P值: {homo['p_value']:.4f}")
            print(f"   结论: {'方差齐性' if homo['is_homogeneous'] else '方差不齐'}")


def main():
    """主函数"""
    print("="*60)
    print("        轻量级数据统计检验软件 - 命令行版本")
    print("="*60)
    
    while True:
        print("\n🔍 请选择分析类型:")
        print("1. 单样本比较")
        print("2. 两样本比较")
        print("3. 回归分析")
        print("4. 退出程序")
        
        while True:
            choice = input("\n请输入选项 (1-3): ")
            
            if choice == '1':
                one_sample_test_cli()
                break
            elif choice == '2':
                two_sample_test_cli()
                break
            elif choice == '3':
                regression_analysis_cli()
                break
            elif choice == '4':
                print("\n👋 感谢使用，再见！")
                return
            else:
                print("❌ 无效选项，请重新输入")
        
        # 询问是否继续
        while True:
            continue_choice = input("\n是否继续分析? (y/n): ").lower()
            if continue_choice in ['y', 'n']:
                break
            else:
                print("❌ 无效输入，请输入 y 或 n")
        
        if continue_choice != 'y':
            print("\n👋 感谢使用，再见！")
            break


if __name__ == "__main__":
    # 检查必要的依赖库
    try:
        import numpy as np
        import pandas as pd
        import scipy.stats as stats
        import matplotlib.pyplot as plt
    except ImportError as e:
        print(f"❌ 缺少必要的依赖库: {e}")
        print("请使用以下命令安装依赖:")
        print("pip install numpy pandas scipy matplotlib")
        sys.exit(1)
    
    main()