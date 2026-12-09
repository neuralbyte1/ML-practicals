

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



url = "https://raw.githubusercontent.com/nycflights13/nycflights13/master/data-raw/flights.csv"

df = pd.read_csv(url)



print(df.head())



df = df[['carrier', 'dep_delay', 'distance']]



print(df.info())



print(df.isnull().sum())



df = df.dropna()



df['delay_status'] = np.where(
    df['dep_delay'] <= 0,
    'On-time',
    'Delayed'
)



print(df['delay_status'].value_counts())



plt.figure(figsize=(12, 6))

sns.boxplot(
    data=df,
    x='carrier',
    y='dep_delay',
    hue='delay_status'
)



plt.title('Departure Delay Distribution by Airline')

plt.xlabel('Airline Carrier')

plt.ylabel('Departure Delay (Minutes)')



plt.legend(title='Delay Status')



plt.show()