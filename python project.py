import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
import numpy as np

# Load Dataset
df = pd.read_csv("covid_data.csv")

# Convert date column
df['Date'] = pd.to_datetime(df['Date'])

# ---------------------------------------------------
# 1. Hospitalization Rate vs Death Rate Over Time
# ---------------------------------------------------
plt.figure(figsize=(12,6))
plt.plot(df['Date'], df['Hospitalizations Rate - Total'],
         label='Hospitalizations Rate - Total')
plt.plot(df['Date'], df['Deaths Rate - Total'],
         label='Deaths Rate - Total')

plt.title('Comparison between hospitalization rate and death rate')
plt.xlabel('Date')
plt.ylabel('Rate')
plt.legend()
plt.show()

# ---------------------------------------------------
# 2. Average Hospitalization Rate by Age Group
# ---------------------------------------------------
age_hosp = df.groupby('Age Group')['Hospitalizations Rate - Total'].mean()

plt.figure(figsize=(10,6))
age_hosp.plot(kind='bar')
plt.title('Average Hospitalization Rate by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Hospitalization Rate')
plt.show()

# ---------------------------------------------------
# 3. Average Case vs Hospitalization Rate by Race
# ---------------------------------------------------
race_data = df.groupby('Race').agg({
    'Case Rate - Total':'mean',
    'Hospitalizations Rate - Total':'mean'
})

race_data.plot(kind='bar', figsize=(10,6))
plt.title('Average Case vs Hospitalization Rate by Race Group')
plt.ylabel('Average Count')
plt.show()

# ---------------------------------------------------
# 4. Correlation Heatmap
# ---------------------------------------------------
plt.figure(figsize=(8,6))

corr = df[['Case Rate - Total',
           'Hospitalizations Rate - Total',
           'Deaths Rate - Total']].corr()

sns.heatmap(corr,
            annot=True,
            cmap='coolwarm')

plt.title('COVID Metrics Correlation')
plt.show()

# ---------------------------------------------------
# 5. Year-wise Correlation Analysis
# ---------------------------------------------------
df['Year'] = df['Date'].dt.year

year_corr = []

for year in sorted(df['Year'].unique()):

    temp = df[df['Year']==year]

    c_h = temp['Case Rate - Total'].corr(
            temp['Hospitalizations Rate - Total'])

    c_d = temp['Case Rate - Total'].corr(
            temp['Deaths Rate - Total'])

    h_d = temp['Hospitalizations Rate - Total'].corr(
            temp['Deaths Rate - Total'])

    year_corr.append([year,c_h,c_d,h_d])

corr_df = pd.DataFrame(year_corr,
                       columns=['Year',
                                'Cases vs Hospitalizations',
                                'Cases vs Deaths',
                                'Hospitalizations vs Deaths'])

plt.figure(figsize=(10,6))

plt.plot(corr_df['Year'],
         corr_df['Cases vs Hospitalizations'],
         marker='o')

plt.plot(corr_df['Year'],
         corr_df['Cases vs Deaths'],
         marker='o')

plt.plot(corr_df['Year'],
         corr_df['Hospitalizations vs Deaths'],
         marker='o')

plt.legend()
plt.title('Year-wise Correlation of COVID Metrics')
plt.ylabel('Correlation Coefficient')
plt.show()

# ---------------------------------------------------
# 6. Linear Regression on Case Rate
# ---------------------------------------------------
x = np.arange(len(df)).reshape(-1,1)
y = df['Case Rate - Total']

model = LinearRegression()
model.fit(x,y)

trend = model.predict(x)

plt.figure(figsize=(12,6))
plt.scatter(df['Date'], y, alpha=0.5)
plt.plot(df['Date'], trend, color='red')

plt.title('COVID-19 Case Rate Over Time with Linear Regression')
plt.xlabel('Date')
plt.ylabel('Case Rate - Total')
plt.show()
