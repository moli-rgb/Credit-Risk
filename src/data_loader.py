import pandas as pd

def read_csv(path):
    df=pd.read_csv(path)
    df.info()
    return df

if __name__=='__main__':
    read_csv('csv/credit_risk_dataset.csv')