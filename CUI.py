# -*- coding: utf-8 -*-
"""
Created on Thu Dec 14 16:58:20 2023

@author: Shinya-XPS310
"""



import GCaMP_AnalysisProgram as ga
import tkinter as tk





data = ga.GCaMP_Analyze('231128_GCaMP_01_20Hz_10s')


num = 4
data.showF(num)




data.dff0(1, 40)


data.output()

df_out =data._df_out
