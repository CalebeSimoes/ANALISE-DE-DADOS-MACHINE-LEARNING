import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Leitura csv
df = pd.read_csv("BASE.csv")
print(df.info)
df_processado = df.copy()
df_processado['TotalCharges'] = pd.to_numeric(df_processado['TotalCharges'], errors = 'coerce')
df_processado.dropna(inplace = True)
df_processado = df_processado.drop('customerID', axis=1)
for column in ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']:
    if df_processado[column].dtype == 'object':
        df_processado[column] = df_processado[column].apply(lambda x: 1 if x == 'Yes' or x == 'Male' else 0)

df_processado = pd.get_dummies(df_processado, drop_first=True)

print("Dados após o pré-processamento:")
print(df_processado)

# Gráfico 1: Qual a proporção de clientes que cancelaram?
sns.countplot(x='Churn', data=df)
plt.title('Distribuição de Churn (Cancelamento)')
plt.show()

# Gráfico 2: Como o tipo de contrato influencia o Churn?
sns.countplot(x='Contract', hue='Churn', data=df)
plt.title('Churn por Tipo de Contrato')
plt.show()

# Gráfico 3: Clientes com mais tempo de casa cancelam menos?
sns.histplot(data=df, x='tenure', hue='Churn', multiple='stack')
plt.title('Distribuição de Churn por Tempo de Contrato (tenure)')
plt.show()

# Separando as features (X) da nossa variável alvo (y)
X = df_processado.drop('Churn', axis=1)
y = df_processado['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
modelo = LogisticRegression(max_iter=1000) # max_iter para garantir que o modelo convirja
modelo.fit(X_train, y_train)

# Fazendo previsões nos dados de teste
previsoes = modelo.predict(X_test)

# Medindo a acurácia
acuracia = accuracy_score(y_test, previsoes)
print(f"Acurácia do modelo: {acuracia:.2f}")

# Exibindo um relatório de classificação completo
print("\nRelatório de Classificação:")
print(classification_report(y_test, previsoes))