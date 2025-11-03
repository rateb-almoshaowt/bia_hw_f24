












import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        self.label_encoders = {}
        
    def load_data(self, file_path):
        """تحميل البيانات من ملفات متعددة التنسيقات"""
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        elif file_path.endswith('.xlsx'):
            return pd.read_excel(file_path)
        else:
            raise ValueError("Format not supported")
    
    def preprocess_data(self, df, target_column=None):
        """معالجة البيانات الأولية"""
        df_clean = df.copy()
        
        # التعامل مع القيم المفقودة
        numerical_cols = df_clean.select_dtypes(include=[np.number]).columns
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        
        if len(numerical_cols) > 0:
            df_clean[numerical_cols] = self.imputer.fit_transform(df_clean[numerical_cols])
        
        # ترميز المتغيرات الفئوية
        for col in categorical_cols:
            if col != target_column:
                self.label_encoders[col] = LabelEncoder()
                df_clean[col] = self.label_encoders[col].fit_transform(df_clean[col].astype(str))
        
        # ترميز المتغير الهدف إذا كان فئوياً
        if target_column and target_column in categorical_cols:
            self.label_encoders[target_column] = LabelEncoder()
            df_clean[target_column] = self.label_encoders[target_column].fit_transform(df_clean[target_column])
        
        # تطبيع البيانات العددية
        if len(numerical_cols) > 0:
            df_clean[numerical_cols] = self.scaler.fit_transform(df_clean[numerical_cols])
        
        return df_clean
    
    def split_data(self, df, target_column, test_size=0.2):
        """تقسيم البيانات إلى تدريب واختبار"""
        X = df.drop(columns=[target_column])
        y = df[target_column]
        return train_test_split(X, y, test_size=test_size, random_state=42)

import numpy as np
from typing import List, Tuple

class Chromosome:
    def __init__(self, feature_mask: List[bool], fitness: float = 0.0):
        self.feature_mask = feature_mask  # قائمة ثنائية تمثل الميزات المختارة
        self.fitness = fitness
        self.num_features = sum(feature_mask)
    
    def __str__(self):
        return f"Features: {self.num_features}, Fitness: {self.fitness:.4f}"
    
    def __repr__(self):
        return self.__str__()

class Population:
    def __init__(self, population_size: int, num_features: int):
        self.population_size = population_size
        self.num_features = num_features
        self.chromosomes = []
        self.initialize_population()
    
    def initialize_population(self):
        """تهيئة السكان بشكل عشوائي"""
        for _ in range(self.population_size):
            # بدء بحلول تحتوي على 30-70% من الميزات
            prob = np.random.uniform(0.3, 0.7)
            feature_mask = np.random.choice([True, False], 
                                          size=self.num_features, 
                                          p=[prob, 1-prob])
            self.chromosomes.append(Chromosome(feature_mask.tolist()))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from typing import List, Tuple

class GeneticAlgorithm:
    def __init__(self, population_size: int, num_features: int, 
                 crossover_rate: float = 0.8, mutation_rate: float = 0.1,
                 elitism_count: int = 2):
        self.population_size = population_size
        self.num_features = num_features
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism_count = elitism_count
        self.population = Population(population_size, num_features)
        
    def evaluate_fitness(self, chromosome: Chromosome, X_train, y_train, X_val, y_val) -> float:
        """تقييم صلاحية الكروموسوم باستخدام نموذج تصنيف"""
        selected_features = [i for i, selected in enumerate(chromosome.feature_mask) if selected]
        
        if len(selected_features) == 0:
            return 0.0
        
        X_train_selected = X_train.iloc[:, selected_features]
        X_val_selected = X_val.iloc[:, selected_features]
        
        # استخدام Random Forest للتقييم
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train_selected, y_train)
        y_pred = model.predict(X_val_selected)
        
        accuracy = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average='weighted')
        
        # مكافأة الحلول التي تستخدم عدد أقل من الميزات
        feature_penalty = 0.1 * (len(selected_features) / self.num_features)
        
        fitness = 0.7 * accuracy + 0.3 * f1 - feature_penalty
        return max(fitness, 0.0)
    
    def selection(self) -> List[Chromosome]:
        """اختيار الآباء باستخدام طريقة البطولة"""
        tournament_size = 3
        selected = []
        
        for _ in range(self.population_size):
            tournament = np.random.choice(self.population.chromosomes, 
                                        tournament_size, 
                                        replace=False)
            winner = max(tournament, key=lambda x: x.fitness)
            selected.append(Chromosome(winner.feature_mask.copy(), winner.fitness))
        
        return selected
    
    def crossover(self, parent1: Chromosome, parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        """عملية التهجين بنقطة قطع واحدة"""
        if np.random.random() > self.crossover_rate:
            return parent1, parent2
        
        crossover_point = np.random.randint(1, self.num_features - 1)
        
        child1_mask = parent1.feature_mask[:crossover_point] + parent2.feature_mask[crossover_point:]
        child2_mask = parent2.feature_mask[:crossover_point] + parent1.feature_mask[crossover_point:]
        
        return Chromosome(child1_mask), Chromosome(child2_mask)
    
    def mutation(self, chromosome: Chromosome) -> Chromosome:
        """عملية التحول العشوائي"""
        mutated_mask = chromosome.feature_mask.copy()
        
        for i in range(self.num_features):
            if np.random.random() < self.mutation_rate:
                mutated_mask[i] = not mutated_mask[i]
        
        return Chromosome(mutated_mask)
    
    def run(self, X_train, y_train, X_val, y_val, generations: int = 100):
        """تشغيل الخوارزمية الجينية"""
        best_fitness_history = []
        avg_fitness_history = []

        for generation in range(generations):
            # تقييم الصلاحية
            for chromosome in self.population.chromosomes:
                chromosome.fitness = self.evaluate_fitness(chromosome, X_train, y_train, X_val, y_val)
            
            # حفظ أفضل الحلول
            self.population.chromosomes.sort(key=lambda x: x.fitness, reverse=True)
            best_chromosome = self.population.chromosomes[0]
            best_fitness_history.append(best_chromosome.fitness)
            avg_fitness = np.mean([c.fitness for c in self.population.chromosomes])
            avg_fitness_history.append(avg_fitness)
            
            print(f"Generation {generation}: Best Fitness = {best_chromosome.fitness:.4f}, "
                  f"Avg Fitness = {avg_fitness:.4f}, "
                  f"Features = {best_chromosome.num_features}")
            
            # إنشاء الجيل الجديد
            new_population = []
            
            # الحفاظ على أفضل الحلول (إليتيزم)
            for i in range(self.elitism_count):
                new_population.append(Chromosome(self.population.chromosomes[i].feature_mask.copy()))
            
            # التكاثر
            while len(new_population) < self.population_size:
                parents = self.selection()
                parent1, parent2 = np.random.choice(parents, 2, replace=False)
                
                child1, child2 = self.crossover(parent1, parent2)
                child1 = self.mutation(child1)
                child2 = self.mutation(child2)
                
                new_population.extend([child1, child2])
        
            self.population.chromosomes = new_population[:self.population_size]
        
        return best_chromosome, best_fitness_history, avg_fitness_history


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

class ResultAnalyzer:
    def __init__(self):
        self.results = {}
    
    def analyze_performance(self, best_chromosome, X_train, y_train, X_test, y_test, feature_names):
        """تحليل أداء النموذج النهائي"""
        selected_features = [i for i, selected in enumerate(best_chromosome.feature_mask) if selected]
        selected_feature_names = [feature_names[i] for i in selected_features]
        
        X_train_selected = X_train.iloc[:, selected_features]
        X_test_selected = X_test.iloc[:, selected_features]
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train_selected, y_train)
        
        y_pred = model.predict(X_test_selected)
        accuracy = accuracy_score(y_test, y_pred)
        
        # تقرير مفصل
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        # أهمية الميزات
        feature_importance = model.feature_importances_
        
        results = {
            'selected_features': selected_feature_names,
            'num_features': len(selected_features),
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'feature_importance': dict(zip(selected_feature_names, feature_importance)),
            'model': model
        }
        
        return results
    
    def plot_results(self, best_fitness_history, avg_fitness_history, results):
        """رسم نتائج الخوارزمية"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # رسم تطور الصلاحية
        ax1.plot(best_fitness_history, label='Best Fitness', color='blue')
        ax1.plot(avg_fitness_history, label='Average Fitness', color='red')
        ax1.set_title('Evolution of Fitness')
        ax1.set_xlabel('Generation')
        ax1.set_ylabel('Fitness')
        ax1.legend()
        ax1.grid(True)
        
        # رسم أهمية الميزات
        feature_names = list(results['feature_importance'].keys())
        importances = list(results['feature_importance'].values())
        
        sorted_indices = np.argsort(importances)[::-1]
        sorted_features = [feature_names[i] for i in sorted_indices]
        sorted_importances = [importances[i] for i in sorted_indices]
        
        ax2.barh(range(len(sorted_features)), sorted_importances)
        ax2.set_yticks(range(len(sorted_features)))
        ax2.set_yticklabels(sorted_features)
        ax2.set_title('Feature Importance')
        ax2.set_xlabel('Importance')
        
        # رسم مصفوفة الارتباك
        sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', ax=ax3)
        ax3.set_title('Confusion Matrix')
        
        # رسم مقارنة عدد الميزات
        ax4.pie([results['num_features'], 
                len(best_chromosome.feature_mask) - results['num_features']],
               labels=['Selected Features', 'Removed Features'],
               autopct='%1.1f%%', startangle=90)
        ax4.set_title('Feature Selection Ratio')
        
        plt.tight_layout()
        plt.show()

from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
import time

class TraditionalMethods:
    def __init__(self):
        self.results = {}
    
    def recursive_feature_elimination(self, X_train, y_train, X_test, y_test, n_features):
        """RFE - إزالة الميزات العودية"""
        start_time = time.time()
        
        model = LogisticRegression(random_state=42, max_iter=1000)
        rfe = RFE(estimator=model, n_features_to_select=n_features)
        X_train_rfe = rfe.fit_transform(X_train, y_train)
        X_test_rfe = rfe.transform(X_test)
        
        model.fit(X_train_rfe, y_train)
        y_pred = model.predict(X_test_rfe)
        accuracy = accuracy_score(y_test, y_pred)
        
        execution_time = time.time() - start_time
        
        return {
            'method': 'RFE',
            'accuracy': accuracy,
            'time': execution_time,
            'selected_features': X_train.columns[rfe.support_].tolist(),
            'num_features': n_features
        }
    
    def select_k_best(self, X_train, y_train, X_test, y_test, k):
        """SelectKBest - اختيار أفضل K ميزة"""
        start_time = time.time()
        
        selector = SelectKBest(score_func=f_classif, k=k)
        X_train_kbest = selector.fit_transform(X_train, y_train)
        X_test_kbest = selector.transform(X_test)
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train_kbest, y_train)
        y_pred = model.predict(X_test_kbest)
        accuracy = accuracy_score(y_test, y_pred)
        
        execution_time = time.time() - start_time
        
        return {
            'method': 'SelectKBest',
            'accuracy': accuracy,
            'time': execution_time,
            'selected_features': X_train.columns[selector.get_support()].tolist(),
            'num_features': k
        }
    
    def compare_methods(self, X_train, y_train, X_test, y_test, ga_results):
        """مقارنة جميع الطرق"""
        n_features = ga_results['num_features']
        
        rfe_results = self.recursive_feature_elimination(X_train, y_train, X_test, y_test, n_features)
        kbest_results = self.select_k_best(X_train, y_train, X_test, y_test, n_features)
        
        comparison = {
            'Genetic_Algorithm': {
                'accuracy': ga_results['accuracy'],
                'num_features': ga_results['num_features'],
                'selected_features': ga_results['selected_features']
            },
            'RFE': rfe_results,
            'SelectKBest': kbest_results
        }
        
        return comparison

# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import base64
import time

class FeatureSelectionApp:
    def __init__(self):
        self.set_page_config()
        
    def set_page_config(self):
        st.set_page_config(
            page_title="Feature Selection using Genetic Algorithm",
            page_icon="🧬",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def run(self):
        st.title("🧬 Feature Selection using Genetic Algorithm")
        st.markdown("""
        This application uses Genetic Algorithms to find the optimal feature subset 
        for your machine learning models.
        """)
        
        # شريط جانبي لتحميل البيانات والإعدادات
        st.sidebar.header("📊 Data Upload")
        uploaded_file = st.sidebar.file_uploader(
            "Upload your dataset", 
            type=['csv', 'xlsx'],
            help="Upload CSV or Excel files"
        )
        
        if uploaded_file is not None:
            self.process_uploaded_file(uploaded_file)
        else:
            self.show_instructions()
               
    def show_instructions(self):
        """عرض تعليمات الاستخدام في الواجهة الرئيسية"""
        import streamlit as st
        st.header("📘 تعليمات الاستخدام")
        st.markdown("""
        **مرحبًا بك في مشروع اختيار الميزات بالخوارزمية الجينية!**

        🔹 لتجربة التطبيق اتبع الخطوات التالية:
        1. قم بتحميل ملف البيانات (بصيغة CSV أو Excel).
        2. اختر العمود الهدف من القائمة (مثلاً: `passed`).
        3. اضبط إعدادات الخوارزمية (الحجم، الأجيال، معدل الطفرة...).
        4. اضغط على زر **Run Genetic Algorithm**.
        5. شاهد النتائج والرسوم البيانية في الأسفل.

        💡 **ملاحظات مهمة:**
        - تأكد أن العمود الهدف يحتوي على قيم فئوية (مثل: yes/no أو 0/1).
        - يجب أن تحتوي البيانات على قيم رقمية ليتعلم النموذج منها.
        - يمكنك المقارنة بين الخوارزمية الجينية والطرق التقليدية في الجدول الأخير.
        """)

    
    def process_uploaded_file(self, uploaded_file):
        """معالجة الملف المرفوع"""
        try:
            # تحميل البيانات
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.sidebar.success(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
            
            # إعدادات الخوارزمية
            st.sidebar.header("⚙️ Algorithm Settings")
            target_column = st.sidebar.selectbox("Select target column", df.columns)
            population_size = st.sidebar.slider("Population size", 20, 200, 50)
            generations = st.sidebar.slider("Number of generations", 10, 500, 100)
            crossover_rate = st.sidebar.slider("Crossover rate", 0.1, 1.0, 0.8)
            mutation_rate = st.sidebar.slider("Mutation rate", 0.01, 0.5, 0.1)
            
            if st.sidebar.button("Run Genetic Algorithm"):
                self.run_genetic_algorithm(df, target_column, population_size, 
                                        generations, crossover_rate, mutation_rate)
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
    
    def run_genetic_algorithm(self, df, target_column, population_size, 
                            generations, crossover_rate, mutation_rate):
        """تشغيل الخوارزمية الجينية وعرض النتائج"""
        with st.spinner("Running Genetic Algorithm..."):
            # معالجة البيانات
            preprocessor = DataPreprocessor()
            df_processed = preprocessor.preprocess_data(df, target_column)
            X_train, X_test, y_train, y_test = preprocessor.split_data(df_processed, target_column)
            
            # تشغيل الخوارزمية الجينية
            ga = GeneticAlgorithm(
                population_size=population_size,
                num_features=X_train.shape[1],
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate
            )
            
            best_chromosome, best_history, avg_history = ga.run(
                X_train, y_train, X_test, y_test, generations
            )
            
            # تحليل النتائج
            analyzer = ResultAnalyzer()
            results = analyzer.analyze_performance(
                best_chromosome, X_train, y_train, X_test, y_test, X_train.columns
            )
            
            # المقارنة مع الطرق التقليدية
            traditional = TraditionalMethods()
            comparison = traditional.compare_methods(X_train, y_train, X_test, y_test, results)
            
            # عرض النتائج
            self.display_results(results, comparison, best_history, avg_history, X_train.columns)
    
    def display_results(self, results, comparison, best_history, avg_history, feature_names):
        """عرض النتائج في واجهة ويب"""
        st.header("🎯 Results")
        
        # المقاييس الرئيسية
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Final Accuracy", f"{results['accuracy']:.4f}")
        with col2:
            st.metric("Number of Selected Features", results['num_features'])
        with col3:
            st.metric("Total Features", len(feature_names))
        with col4:
            reduction = ((len(feature_names) - results['num_features']) / len(feature_names)) * 100
            st.metric("Feature Reduction", f"{reduction:.1f}%")
        
        # الميزات المختارة
        st.subheader("📋 Selected Features")
        selected_df = pd.DataFrame({
            'Feature': results['selected_features'],
            'Importance': [results['feature_importance'][f] for f in results['selected_features']]
        }).sort_values('Importance', ascending=False)
        
        st.dataframe(selected_df)
        
        # الرسوم البيانية
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(best_history, label='Best Fitness')
            ax.plot(avg_history, label='Average Fitness')
            ax.set_xlabel('Generation')
            ax.set_ylabel('Fitness')
            ax.set_title('Evolution of Fitness')
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(10, 6))
            importances = list(results['feature_importance'].values())
            features = list(results['feature_importance'].keys())
            
            sorted_idx = np.argsort(importances)[-10:]  # أفضل 10 ميزات
            ax.barh(range(len(sorted_idx)), [importances[i] for i in sorted_idx])
            ax.set_yticks(range(len(sorted_idx)))
            ax.set_yticklabels([features[i] for i in sorted_idx])
            ax.set_xlabel('Importance')
            ax.set_title('Top 10 Feature Importances')
            st.pyplot(fig)
        
        # المقارنة مع الطرق التقليدية
        st.subheader("🆚 Comparison with Traditional Methods")
        
        comparison_data = []
        for method, data in comparison.items():
            comparison_data.append({
                'Method': method,
                'Accuracy': data['accuracy'],
                'Number of Features': data['num_features'],
                'Execution Time (s)': data.get('time', 'N/A')
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df)
        
        # رسم مقارنة الدقة
        fig, ax = plt.subplots(figsize=(10, 6))
        methods = comparison_df['Method']
        accuracies = comparison_df['Accuracy']
        
        bars = ax.bar(methods, accuracies, color=['blue', 'green', 'orange'])
        ax.set_ylabel('Accuracy')
        ax.set_title('Accuracy Comparison Across Methods')
        
        # إضافة قيم على الأعمدة
        for bar, accuracy in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{accuracy:.4f}', ha='center', va='bottom')
        
        st.pyplot(fig)
                # ---- New Comparison Visualization ----
        st.subheader("📈 Performance Comparison")

        # رسم مقارنة عدد الميزات بين الطرق الثلاث
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        num_features = comparison_df['Number of Features']
        ax2.bar(methods, num_features, color=['blue', 'green', 'orange'])
        ax2.set_ylabel('Number of Selected Features')
        ax2.set_title('Number of Selected Features by Method')

        for bar, n_feat in zip(ax2.patches, num_features):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, str(n_feat),
                    ha='center', va='bottom', fontsize=10)

        st.pyplot(fig2)

        # جدول تفصيلي أكثر مع إبراز الطريقة الأفضل
        st.markdown("### 🏆 Best Performing Method")
        best_method = comparison_df.loc[comparison_df['Accuracy'].idxmax()]
        st.success(f"**Best Method:** {best_method['Method']}  \n"
                   f"**Accuracy:** {best_method['Accuracy']:.4f}  \n"
                   f"**Selected Features:** {best_method['Number of Features']}")


if __name__ == "__main__":
    app = FeatureSelectionApp()
    app.run()


import streamlit as st

st.write("مرحبًا")