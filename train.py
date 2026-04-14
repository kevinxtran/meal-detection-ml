#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pandas as pd
from joblib import dump, load
from datetime import timedelta
from scipy.fftpack import fft, ifft,rfft
from sklearn.utils import shuffle
from sklearn.model_selection import KFold, RepeatedKFold    
from sklearn.tree import DecisionTreeClassifier
pd.options.mode.chained_assignment = None

insulinData=pd.read_csv('InsulinData.csv',low_memory=False,usecols=['Date','Time','BWZ Carb Input (grams)'])
CGMData=pd.read_csv('CGMData.csv',low_memory=False,usecols=['Date','Time','Sensor Glucose (mg/dL)'])
insulinData['date_time_stamp']=pd.to_datetime(insulinData['Date'] + ' ' + insulinData['Time'])
CGMData['date_time_stamp']=pd.to_datetime(CGMData['Date'] + ' ' + CGMData['Time'])
insulinDataP2=pd.read_csv('Insulin_patient2.csv',low_memory=False,usecols=['Date','Time','BWZ Carb Input (grams)'])
CGMDataP2=pd.read_csv('CGM_patient2.csv',low_memory=False,usecols=['Date','Time','Sensor Glucose (mg/dL)'])
insulinDataP2['date_time_stamp']=pd.to_datetime(insulinDataP2['Date'] + ' ' + insulinDataP2['Time'])
CGMDataP2['date_time_stamp']=pd.to_datetime(CGMDataP2['Date'] + ' ' + CGMDataP2['Time'])

def createmealdata(insulinData,CGMData,dateidentifier):
    insulin=insulinData.copy()
    insulin=insulin.set_index('date_time_stamp')
    find_2_5_hours_time=insulin.sort_values(by='date_time_stamp',ascending=True).dropna().reset_index()
    find_2_5_hours_time['BWZ Carb Input (grams)'].replace(0.0,np.nan,inplace=True)
    find_2_5_hours_time=find_2_5_hours_time.dropna()
    find_2_5_hours_time=find_2_5_hours_time.reset_index().drop(columns='index')
    timestamp=[]
    val=0
    for idx,i in enumerate(find_2_5_hours_time['date_time_stamp']):
        try:
            val=(find_2_5_hours_time['date_time_stamp'][idx+1]-i).seconds / 60.0
            if val >= 120:
                timestamp.append(i)
        except KeyError:
            break
    
    l1=[]
    if dateidentifier==1:
        for idx,i in enumerate(timestamp):
            start=pd.to_datetime(i - timedelta(minutes=30))
            end=pd.to_datetime(i + timedelta(minutes=120))
            getData=i.date().strftime('%#m/%#d/%Y')
            l1.append(CGMData.loc[CGMData['Date']==getData].set_index('date_time_stamp').between_time(start_time=start.strftime('%#H:%#M:%#S'),end_time=end.strftime('%#H:%#M:%#S'))['Sensor Glucose (mg/dL)'].values.tolist())
        return pd.DataFrame(l1)
    else:
        for idx,i in enumerate(timestamp):
            start=pd.to_datetime(i - timedelta(minutes=30))
            end=pd.to_datetime(i + timedelta(minutes=120))
            getData=i.date().strftime('%Y-%m-%d')
            l1.append(CGMData.loc[CGMData['Date']==getData].set_index('date_time_stamp').between_time(start_time=start.strftime('%H:%M:%S'),end_time=end.strftime('%H:%M:%S'))['Sensor Glucose (mg/dL)'].values.tolist())
        return pd.DataFrame(l1)

mealData=createmealdata(insulinData,CGMData,1)
mealData1=createmealdata(insulinDataP2,CGMDataP2,2)
mealData=mealData.iloc[:,0:24]
mealData1=mealData1.iloc[:,0:24]

def createnomealdata(insulinData,CGMData):
    insulin_no_meal_df=insulinData.copy()
    test1=insulin_no_meal_df.sort_values(by='date_time_stamp',ascending=True).replace(0.0,np.nan).dropna().copy()
    test1=test1.reset_index().drop(columns='index')
    stamp=[]
    for idx,i in enumerate(test1['date_time_stamp']):
        try:
            val=(test1['date_time_stamp'][idx+1]-i).seconds//3600
            if val >=4:
                stamp.append(i)
        except KeyError:
            break
    dataset=[]
    for idx, i in enumerate(stamp):
        iteration_dataset=1
        try:
            data_length_24=len(CGMData.loc[(CGMData['date_time_stamp']>=stamp[idx]+pd.Timedelta(hours=2))&(CGMData['date_time_stamp']<stamp[idx+1])])//24
            while (iteration_dataset<=data_length_24):
                if iteration_dataset==1:
                    dataset.append(CGMData.loc[(CGMData['date_time_stamp']>=stamp[idx]+pd.Timedelta(hours=2))&(CGMData['date_time_stamp']<stamp[idx+1])]['Sensor Glucose (mg/dL)'][:iteration_dataset*24].values.tolist())
                    iteration_dataset+=1
                else:
                    dataset.append(CGMData.loc[(CGMData['date_time_stamp']>=stamp[idx]+pd.Timedelta(hours=2))&(CGMData['date_time_stamp']<stamp[idx+1])]['Sensor Glucose (mg/dL)'][(iteration_dataset-1)*24:(iteration_dataset)*24].values.tolist())
                    iteration_dataset+=1
        except IndexError:
            break
    return pd.DataFrame(dataset)

noMealData=createnomealdata(insulinData,CGMData)
noMealData1=createnomealdata(insulinDataP2,CGMDataP2)

def createmealfeaturematrix(mealData):
    index=mealData.isna().sum(axis=1).replace(0,np.nan).dropna().where(lambda x:x>6).dropna().index
    cleanMealData=mealData.drop(mealData.index[index]).reset_index().drop(columns='index')
    cleanMealData=cleanMealData.interpolate(method='linear',axis=1)
    indexdrop=cleanMealData.isna().sum(axis=1).replace(0,np.nan).dropna().index
    cleanMealData=cleanMealData.drop(mealData.index[indexdrop]).reset_index().drop(columns='index')
    
    cleanMealData=cleanMealData.dropna().reset_index().drop(columns='index')
    firstPowMax=[]
    firstIndexMax=[]
    secondPowMax=[]
    secondIndexMax=[]
    thirdPowMax=[]
    for i in range(len(cleanMealData)):
        arr=abs(rfft(cleanMealData.iloc[:,0:30].iloc[i].values.tolist())).tolist()
        orderarr=abs(rfft(cleanMealData.iloc[:,0:30].iloc[i].values.tolist())).tolist()
        orderarr.sort()
        firstPowMax.append(orderarr[-2])
        secondPowMax.append(orderarr[-3])
        thirdPowMax.append(orderarr[-4])
        firstIndexMax.append(arr.index(orderarr[-2]))
        secondIndexMax.append(arr.index(orderarr[-3]))
    mealMat=pd.DataFrame()

    mealMat['secondPowMax']=secondPowMax
    mealMat['thirdPowMax']=thirdPowMax

    tm=cleanMealData.iloc[:,22:25].idxmin(axis=1)
    maximum=cleanMealData.iloc[:,5:19].idxmax(axis=1)
    l1=[]
    secondDifferential=[]
    stddev=[]
    for i in range(len(cleanMealData)):
        l1.append(np.diff(cleanMealData.iloc[:,maximum[i]:tm[i]].iloc[i].tolist()).max())
        secondDifferential.append(np.diff(np.diff(cleanMealData.iloc[:,maximum[i]:tm[i]].iloc[i].tolist())).max())
        stddev.append(np.std(cleanMealData.iloc[i]))

    mealMat['2ndDifferential']=secondDifferential
    mealMat['stddev']=stddev
    return mealMat

mealMat=createmealfeaturematrix(mealData)
mealMat1=createmealfeaturematrix(mealData1)
mealMat=pd.concat([mealMat,mealMat1]).reset_index().drop(columns='index')

def createnomealfeaturematrix(noMealData):
    removeNoMealIndex=noMealData.isna().sum(axis=1).replace(0,np.nan).dropna().where(lambda x:x>5).dropna().index
    cleanNoMealData=noMealData.drop(noMealData.index[removeNoMealIndex]).reset_index().drop(columns='index')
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

noMealMat=createnomealfeaturematrix(noMealData)
noMealMat1=createnomealfeaturematrix(noMealData1)
noMealMat=pd.concat([noMealMat,noMealMat1]).reset_index().drop(columns='index')

mealMat['label']=1
noMealMat['label']=0
fin=pd.concat([mealMat,noMealMat]).reset_index().drop(columns='index')
dataset=shuffle(fin,random_state=1).reset_index().drop(columns='index')
kfold = KFold(n_splits=10,shuffle=False)
principaldata=dataset.drop(columns='label')
score = []
model=DecisionTreeClassifier(criterion="entropy")

for train_index, test_index in kfold.split(principaldata):
    X_train,X_test,y_train,y_test = principaldata.loc[train_index],principaldata.loc[test_index],    dataset.label.loc[train_index],dataset.label.loc[test_index]
    model.fit(X_train,y_train)
    score.append(model.score(X_test,y_test))

classifier=DecisionTreeClassifier(criterion='entropy')
X, y= principaldata, dataset['label']
classifier.fit(X,y)
dump(classifier, 'classifier.pickle')





