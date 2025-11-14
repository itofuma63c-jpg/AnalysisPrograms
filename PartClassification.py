# -*- coding: utf-8 -*-
"""
Created on Wed Jan 10 10:29:04 2024

@author: Shinya-XPS310
"""


import pandas as pd
import numpy as np
import platform

def spike_or_not(hd):
    col_num = hd.shape[0]
    result_series = pd.Series(index= [], )
    result = []
    for i in range (col_num):
        if hd.iloc[i] == 0:
            result.append(0)
        else:
            result.append(1)
    result_series = pd.Series(data=result)
    return result_series
            
        
        
        
class part_classification:
    
    def __init__(self, frequency, pulses):
        
        self.frequency = frequency
        self.pulses = pulses
        self.df_result = pd.DataFrame(index= [], columns= [])
        self.ind_result = []
        
        self.soma_file = 'soma_' + str(self.frequency) +'Hz.xlsx'
        self.proximal_file = 'proximal_' + str(self.frequency) +'Hz.xlsx'
        self.distal_file = 'distal_' + str(self.frequency) +'Hz.xlsx'
        
        try:
            if platform.system() == 'Windows':
                self.soma_path = f'E:\FieldStimulation\FS_GCaMP\Frequency\\frequency_soma\{self.soma_file}'
                self.proximal_path = f'E:\FieldStimulation\FS_GCaMP\Frequency\\frequency_proximal\{self.proximal_file}'
                self.distal_path = f'E:\FieldStimulation\FS_GCaMP\Frequency\\frequency_distal\{self.distal_file}'
            elif platform.system() == 'Darwin':
                self.soma_path = fr'/Volumes/My Passport/FieldStimulation/FS_GCaMP/Frequency/frequency_soma/{self.soma_file}'
                self.proximal_path = fr'/Volumes/My Passport/FieldStimulation/FS_GCaMP/Frequency/frequency_proximal/{self.proximal_file}'
                self.distal_path = fr'/Volumes/My Passport/FieldStimulation/FS_GCaMP/Frequency/frequency_distal/{self.distal_file}'
        except OSError:
            print('This platform is not supported.')
            
        self.df_soma = pd.read_excel(self.soma_path, sheet_name=str(self.pulses)+'pls', index_col=0)
        self.df_proximal = pd.read_excel(self.proximal_path, sheet_name=str(self.pulses)+'pls', index_col=0)
        self.df_distal = pd.read_excel(self.distal_path, sheet_name=str(self.pulses)+'pls', index_col=0)
        
        hd_soma = self.df_soma.iloc[0,:]
        hd_proximal = self.df_proximal.iloc[0,:]
        hd_distal = self.df_distal.iloc[0,:]
             
        soma_spike = spike_or_not(hd_soma)
        proximal_spike = spike_or_not(hd_proximal)
        distal_spike = spike_or_not(hd_distal)
        
        self.df_result = pd.concat([self.df_result, soma_spike], axis=1, sort=False)
        self.df_result = pd.concat([self.df_result, proximal_spike], axis=1, sort=False)
        self.df_result = pd.concat([self.df_result, distal_spike], axis=1, sort=False)
        
        self.ind_soma = self.df_soma.columns.values
        
        for ind in self.ind_soma:
            self.ind_result.append(ind.replace('_soma',''))
            
        self.df_result.columns = ['soma', 'proximal', 'distal']
        self.df_result.index = self.ind_result
        
        
        
            
        
            
        
            
            
            
        
        
        
        
        
 
       
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        

        