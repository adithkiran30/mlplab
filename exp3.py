import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings as wr
wr.filterwarnings("ignore")

file_path =  r'C:\Users\adith\OneDrive\Desktop\MLP LAB\WineQT.csv'

df = pd.read_csv(file_path)
print("Dimension is", df.shape)
print(df.info())
print("Column information:", df.columns.tolist())

quality_counts = df['quality'].value_counts()
plt.bar(quality_counts.index, quality_counts,color='deeppink')
plt.title('Count plots of Quality')
plt.xlabel('Quality')
plt.ylabel('Count')
plt.show()

sns.swarmplot(x='quality', y='alcohol', data=df, palette='viridis')
plt.title('Swarm plot of Quality and Alcohol')
plt.xlabel('Quality')
plt.ylabel('Alcohol')
plt.show()

sns.set_palette('Pastel1')
sns.pairplot(df)
plt.suptitle('Pair Plot for DataFrame')
plt.show()

df['quality'] = df['quality'].astype(str)
sns.violinplot(x="quality", y="alcohol", data=df, palette={'3':'lightcoral', '4':'lightblue', '5':'lightgreen', '6':'gold', '7':'lightskyblue', '8':'lightpink'}, alpha=0.7)
plt.title('Violin Plot for Quality and Alcohol')
plt.xlabel('Quality')
plt.ylabel('Alcohol')
plt.show()    

sns.boxplot(x='quality', y='alcohol', data=df)
plt.show()

sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='Pastel2',linewidths=2)
plt.title('Correlation Heatmap')
plt.show()