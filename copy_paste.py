#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan  6 15:29:04 2024

@author: macuser
"""


import pandas as pd
import numpy as np
import platform
import re

class CopyPaste():
    
    def __init__(self, data_name):
        self.data_name = data_name
        self.raw_data = self.data_name +'.xlsx'
        ind1 = ['Half Decay Time(s)','max dF/F0']
        ind2 = list(range(1, 241))
        self.ind = ind1 + ind2
    
        self.df_result = pd.DataFrame(index=[], columns= [])
        
        try:
            if platform.system() == 'Windows':
                self.file_path = f'E:\FieldStimulation\FS_GCaMP\ResultsProcessed\{self.raw_data}'
            elif platform.system() == 'Darwin':
                self.file_path = fr'/Volumes/My Passport/FieldStimulation/FS_GCaMP/ResultsProcessed/{self.raw_data}'
        except OSError:
            print('This platform is not supported.')
            
        
        self.df_dict = pd.read_excel(self.file_path, sheet_name=None) #複数シートの読み込み
        
    def Output(self, index_num):
        
        for sheet_name, df in self.df_dict.items():           
            _sr = df.iloc[:, index_num]
            self.df_result = pd.concat([self.df_result, _sr], axis=1, sort=False)
            
        self.df_result.set_axis(self.ind)
        

class TraitCopyPaste():
    
    def __init__(self, data_name):
        self.data_name = data_name
        self.raw_data = self.data_name +'.xlsx'
        
        self.df_result = pd.DataFrame(index=[], columns= [])
        
        try:
            if platform.system() == 'Windows':
                self.file_path = f'E:\FieldStimulation\FS_GCaMP\Each Cell\{self.raw_data}'
            elif platform.system() == 'Darwin':
                self.file_path = fr'/Volumes/My Passport/FieldStimulation/FS_GCaMP/Each Cell/{self.raw_data}'
        except OSError:
            print('This platform is not supported.')
            
        self.df_dict = pd.read_excel(self.file_path, sheet_name=None) #複数シートの読み込み
        _df = self.df_dict['soma 1']
        self.ac_num = _df.shape[1]  
        
        self.ind = ['soma', 'proximal', 'distal']
        col = list(range(1, self.ac_num+1))
       
       
       
        
    def TraitOutput(self, cell_num, trait_key):
        
        self.df_result = pd.DataFrame(index= [], columns= [])
        
        if trait_key == 'h':
            trait = 0
            for sheet_name, df in self.df_dict.items():    
                if sheet_name == f'soma {cell_num}':
                    _df = df.iloc[trait, 0:self.ac_num]
                    _df2 = _df.reset_index(drop=True)
                    self.df_result = pd.concat([self.df_result, _df2], axis=1, sort=False)
                    
                elif sheet_name == f'proximal {cell_num}':
                    _df = df.iloc[trait, 0:self.ac_num]
                    _df2 = _df.reset_index(drop=True)
                    self.df_result = pd.concat([self.df_result, _df2], axis=1, sort=False)
                    
                elif sheet_name == f'distal {cell_num}':
                    _df = df.iloc[trait, 0:self.ac_num]
                    _df2 = _df.reset_index(drop=True)
                    self.df_result = pd.concat([self.df_result, _df2], axis=1, sort=False)
                    
            self.df_result = self.df_result.drop(index=0, axis=0)
            self.df_result = self.df_result.T
            self.df_result.index = self.ind
        
       
        
        elif trait_key == 'm':
            trait = 1
            for sheet_name, df in self.df_dict.items():    
                if sheet_name == f'soma {cell_num}':
                    _df = df.iloc[trait, 0:self.ac_num]
                    _df2 = _df.reset_index(drop=True)
                    self.df_result = pd.concat([self.df_result, _df2], axis=1, sort=False)
                    
                elif sheet_name == f'proximal {cell_num}':
                    _df = df.iloc[trait, 0:self.ac_num]
                    _df2 = _df.reset_index(drop=True)
                    self.df_result = pd.concat([self.df_result, _df2], axis=1, sort=False)
                    
                elif sheet_name == f'distal {cell_num}':
                    _df = df.iloc[trait, 0:self.ac_num]
                    _df2 = _df.reset_index(drop=True)
                    self.df_result = pd.concat([self.df_result, _df2], axis=1, sort=False)
                    
            self.df_result = self.df_result.drop(index=0, axis=0)
            self.df_result = self.df_result.T
            self.df_result.index = self.ind
            

       
        
        
            
        
        
        
        
        
            
            
        
        
        
        
        
            