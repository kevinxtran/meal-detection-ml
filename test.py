#!/usr/bin/env python
# coding: utf-8
import numpy as np
import pandas as pd
from joblib import dump, load
from datetime import timedelta
from scipy.fftpack import fft, ifft,rfft
from sklearn.utils import shuffle
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier
pd.options.mode.chained_assignment = None

data=pd.read_csv('test.csv',header=None)

def createnomealfeaturematrix(non_meal_data):
    index_to_remove_non_meal=non_meal_data.isna().sum(axis=1).replace(0,np.nan).dropna().where(lambda x:x>5).dropna().index
    cleanNoMealData=non_meal_data.drop(non_meal_data.index[index_to_remove_non_meal]).reset_index().drop(columns='index')
    cleanNoMealData=cleanNoMealData.interpolate(method='linear',axis=1)
    indexdrop=cleanNoMealData.isna().sum(axis=1).replace(0,np.nan).dropna().index
    cleanNoMealData=cleanNoMealData.drop(cleanNoMealData.index[indexdrop]).reset_index().drop(columns='index')
    noMealMat=pd.DataFrame()
    
    firstPowMax=[]
    firstIndexMax=[]
    secondPowMax=[]
    secondIndexMax=[]
    thirdPowMax=[]

    for i in range(len(cleanNoMealData)):
        arr=abs(rfft(cleanNoMealData.iloc[:,0:24].iloc[i].values.tolist())).tolist()
        orderarr=abs(rfft(cleanNoMealData.iloc[:,0:24].iloc[i].values.tolist())).tolist()
        orderarr.sort()
        firstPowMax.append(orderarr[-2])
        secondPowMax.append(orderarr[-3])
        thirdPowMax.append(orderarr[-4])
        firstIndexMax.append(arr.index(orderarr[-2]))
        secondIndexMax.append(arr.index(orderarr[-3]))

    noMealMat['secondPowMax']=secondPowMax
    noMealMat['thirdPowMax']=thirdPowMax

    firstDifferential=[]
    secondDifferential=[]
    stddev=[]

    for i in range(len(cleanNoMealData)):
        firstDifferential.append(np.diff(cleanNoMealData.iloc[:,0:24].iloc[i].tolist()).max())
        secondDifferential.append(np.diff(np.diff(cleanNoMealData.iloc[:,0:24].iloc[i].tolist())).max())
        stddev.append(np.std(cleanNoMealData.iloc[i]))

    noMealMat['2ndDifferential']=secondDifferential
    noMealMat['stddev']=stddev
    return noMealMat

dataset=createnomealfeaturematrix(data)

from joblib import dump, load
with open('classifier.pickle', 'rb') as pre_trained:
    pickle_file = load(pre_trained)
    predict = pickle_file.predict(dataset)    
    pre_trained.close()

pd.DataFrame(predict).to_csv('Result.csv',index=False,header=False)