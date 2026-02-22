from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
import seaborn as sns
import warnings
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import classification_report
from sklearn.cluster import SpectralClustering, AffinityPropagation
warnings.filterwarnings("ignore")

# Process all proteins
PROTEINS = {
    "KIBA_P1":  ("KIBA_Protein1.xlsx", "KIBA_Protein1_affinity"),
    "KIBA_P2": ("KIBA_Protein2.xlsx", "KIBA_Protein2_affinity"),
    "KIBA_P3":  ("KIBA_Protein3.xlsx", "KIBA_Protein3_affinity"),
    "KIBA_P4": ("KIBA_Protein4.xlsx", "KIBA_Protein4_affinity"),
    "KIBA_P5":  ("KIBA_Protein5.xlsx", "KIBA_Protein5_affinity"),
}


models = {
    "SVM": SVC(kernel='rbf', C=10, gamma=0.01, class_weight='balanced', probability=True, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Naive Bayes": GaussianNB()
}

clustering_methods = {
    "KMeans": KMeans(n_clusters=2, random_state=42, n_init=50),
    "GMM": GaussianMixture(n_components=2, random_state=42),
    "Agglomerative": AgglomerativeClustering(n_clusters=2),
    "Spectral": SpectralClustering(n_clusters=2, affinity='nearest_neighbors', assign_labels='kmeans', random_state=42),
    "Hierarchical": AgglomerativeClustering(n_clusters=2)

}

def clean_inf(df_syn):
    for col in df_syn.columns:
        # Fill NaNs with 0
        df_syn[col] = df_syn[col].fillna(0)

        # Replace various infinity representations with np.nan
        df_syn[col] = df_syn[col].replace(['Infinity', 'inf', 'Inf', np.inf, -np.inf], np.nan)

        # Only apply to numeric columns
        if pd.api.types.is_numeric_dtype(df_syn[col]):
            # Replace np.nan with column max
            if df_syn[col].dropna().empty:
                df_syn[col] = df_syn[col].fillna(0)  # If column still empty, use 0
            else:
                max_val = df_syn[col].dropna().max()
                df_syn[col] = df_syn[col].fillna(max_val)

    return df_syn

def plot_correlation_heatmap(df, protein_name, features):
    corr_matrix = df[features].corr()
    plt.figure(figsize=(18, 15))
    sns.heatmap( corr_matrix,cmap='coolwarm',center=0, annot=True, fmt=".2f",annot_kws={"size": 6},linewidths=0.5, square=True,cbar_kws={"shrink": 0.6})
    plt.title(f"{protein_name} - Feature Correlation Heatmap", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)

    plt.tight_layout()
    plt.show()

def process_protein(name, file, affinity_col):
    
    df_syn = pd.read_excel(file, sheet_name="synthetic drugs").fillna(0)
    df_apo = pd.read_excel(file, sheet_name="apocarotenoids").fillna(0)

    df_syn = df_syn.rename(columns={affinity_col: f"{name}_affinity"})
    df_apo = df_apo.rename(columns={affinity_col: f"{name}_affinity"})
    target = f"{name}_affinity"

    df_syn = clean_inf(df_syn)
    df_apo = clean_inf(df_apo)
    features = [col for col in df_syn.select_dtypes(include=[np.number]).columns if col != target]


    plot_correlation_heatmap(df_syn, name, features)


    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_syn[features])

    agreement_scores = []

    for method_name, clusterer in clustering_methods.items():
        print(f"\n--- Using {method_name} Clustering ---")

        labels = clusterer.fit_predict(X_scaled)

        df_temp = df_syn.copy()
        df_temp['cluster'] = labels

        cluster_means = df_temp.groupby('cluster')[target].mean()
        classA_cluster = cluster_means.idxmin()
        df_temp['class'] = df_temp['cluster'].apply(lambda x: 1 if x == classA_cluster else 0)

        for model_name, model in models.items():
            model_clone = clone(model)
            model_clone.fit(df_temp[features], df_temp['class'])
           
            df_temp['source'] = 'synthetic'
            df_apo['source'] = 'apo'
            combined = pd.concat([df_temp, df_apo], ignore_index=True)
            combined_scaled = scaler.fit_transform(combined[features])
            combined['combined_cluster'] = KMeans(n_clusters=2, random_state=42, n_init=50).fit_predict(combined_scaled)
            cluster_means_combined = combined.groupby('combined_cluster')[target].mean()
            combined_classA = cluster_means_combined.idxmin()
            combined['combined_class'] = combined['combined_cluster'].apply(lambda x: 1 if x == combined_classA else 0)

            print(f"\n--- Synthetic Drug Comparison for {name} ({method_name} + {model_name}) ---")
            comparison = df_temp[['Ligand', 'class']].merge(
                combined[combined['source'] == 'synthetic'][['Ligand', 'combined_class']],
                on='Ligand'
            )
            match_rate = np.mean(comparison['class'] == comparison['combined_class'])
            print(f"{name} - {method_name} + {model_name} Agreement Rate: {match_rate*100:.2f}%")

            agreement_scores.append({
                'Protein': name,
                'Clustering': method_name,
                'Model': model_name,
                'Accuracy': match_rate * 100
            })

    return agreement_scores

def plot_agreement_scores(all_scores):
    df_scores = pd.DataFrame(all_scores)
    proteins = df_scores['Protein'].unique()
    clustering_methods = df_scores['Clustering'].unique()
    model_names = df_scores['Model'].unique()

    for protein in proteins:
        plt.figure(figsize=(14, 6))
        df_subset = df_scores[df_scores['Protein'] == protein]
        x = np.arange(len(model_names))
        bar_width = 0.15

        for i, cluster_name in enumerate(clustering_methods):
            cluster_scores = df_subset[df_subset['Clustering'] == cluster_name].sort_values(by="Model")
            plt.bar(x + i * bar_width, cluster_scores['Accuracy'], width=bar_width, label=cluster_name)

        plt.xticks(x + bar_width * (len(clustering_methods) / 2), model_names, rotation=45)
        plt.ylabel("Synthetic Class Agreement (%)")
        plt.title(f"{protein}: Synthetic vs Combined Class Agreement")
        plt.legend()
        plt.grid(True, axis='y')
        plt.tight_layout()
        plt.show()

all_scores = []
for protein, (file, affinity_col) in PROTEINS.items():
    all_scores.extend(process_protein(protein, file, affinity_col))

plot_agreement_scores(all_scores)
