#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  4 18:43:03 2023

@author: macuser
"""
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  8 16:05:06 2023

@author: Shinya-XPS310
"""


import pandas as pd
import numpy as np
import platform
import re



"""
ファイルの読み込み
"""


class GCaMP_Analyze():
    
    def __init__(self, data_name,  frame_rate = 2):
       
        self.data_name = data_name
        m = re.findall(r'\d+', self.data_name)
        self.frame_rate = frame_rate       
        self.raw_data = self.data_name +'.xlsx'
        self.date = m[0]
        self.session = m[1]
       
        
        try:
            if platform.system() == 'Windows':
                self.file_path = f'E:\FieldStimulation\FS_GCaMP\Resluts\{self.raw_data}'
            elif platform.system() == 'Darwin':
                self.file_path = fr'/Volumes/My Passport/FieldStimulation/FS_GCaMP/Resluts/{self.raw_data}'
        except OSError:
            print('This platform is not supported.')
       
            
       
            """ファイルの読みこみ"""
            
    def showF(self, sheet_num):
        
        self.sheet_num = sheet_num    
        self.df = pd.read_excel(self.file_path, index_col=[0], sheet_name = f'Sheet{self.sheet_num}')
        self.out_data = 'Processed_' + self.data_name  +  f'_sheet{self.sheet_num}.xlsx'#データの出力先を決定
        self.num_of_cells = int(self.df.shape[1]/6) #細胞数の取得
        self.num_of_frames = self.df.shape[0]

        self.frames = list(range(1, self.num_of_frames+1))
        self.ind_f = [n/self.frame_rate for n in self.frames]
        self.df_f = pd.DataFrame(np.zeros((self.num_of_frames, 3*self.num_of_cells)),
                             index = self.frames)
        
        
        """列名をつける.BG平均をとる。BGを引いたものをｄｆ＿ｆにいれる"""
        
        col = []
        col_f = []
        self.col_out =[]
        self.col_fin =[]

        for i in range (self.num_of_cells):
            col.append(f'soma_{i+1}')
            col.append(f'soma_{i+1}_BG')
            col.append(f'thick_dendrite_{i+1}')
            col.append(f'thick_dendrite_{i+1}_BG')
            col.append(f'thin_dendrite_{i+1}')
            col.append(f'thin_dendrite_{i+1}_BG')
            
            col_f.append(f'F_soma_{i+1}')
            col_f.append(f'F_thick_dendrite_{i+1}')
            col_f.append(f'F_thin_dendrite_{i+1}')
            
            self.col_out.append(f'dF/F0_soma_{i+1}')
            self.col_out.append(f'dF/F0_thick_dendrite_{i+1}')
            self.col_out.append(f'dF/F0_thin_dendrite_{i+1}')
            
            self.col_fin.append(f'{self.date}_{self.session}_ac{self.sheet_num}_soma_{i+1}')
            self.col_fin.append(f'{self.date}_{self.session}_ac{self.sheet_num}_thick_dendrite_{i+1}')
            self.col_fin.append(f'{self.date}_{self.session}_ac{self.sheet_num}_thin_dendrite_{i+1}')
            
            
            
        self.df.columns = col
        self.df_f.columns = col_f
        
        

            
        for i in range (self.num_of_cells):    
            mean_BG_soma = self.df[f'soma_{i+1}_BG'].mean()
            mean_BG_thick_dendrite = self.df[f'thick_dendrite_{i+1}_BG'].mean()
            mean_BG_thin_dendtite = self.df[f'thin_dendrite_{i+1}_BG'].mean()
           
            _df = self.df.loc[:, [f'soma_{i+1}', f'thick_dendrite_{i+1}',  f'thin_dendrite_{i+1}']]
          
            _df.loc[:, f'soma_{i+1}'] -=  mean_BG_soma
            _df.loc[:, f'thick_dendrite_{i+1}'] -= mean_BG_thick_dendrite
            _df.loc[:, f'thin_dendrite_{i+1}'] -=  mean_BG_thin_dendtite
            
            _df.plot()

            self.df_f[[f'F_soma_{i+1}', f'F_thick_dendrite_{i+1}',  f'F_thin_dendrite_{i+1}']] = _df
         
        
        self.df_out = self.df_f.copy()
        self.df_out.columns = self.col_out

        """
        F0を決める　　df/f0　をだす　　手前で波形をみてbaselineをきめる。　なのでここから先はメソッド化したい
        """
        
    def dff0(self, F0_st, F0_end):
        
        for i in range (self.num_of_cells):
            F0_soma = self.df_f.loc[F0_st : F0_end, f'F_soma_{i+1}'].mean()
            F0_thick_dend = self.df_f.loc[F0_st : F0_end, f'F_thick_dendrite_{i+1}'].mean()
            F0_thin_dend = self.df_f.loc[F0_st : F0_end, f'F_thin_dendrite_{i+1}'].mean()
            
            self.df_out.loc[:, f'dF/F0_soma_{i+1}'] -= F0_soma
            self.df_out[f'dF/F0_soma_{i+1}'] /= F0_soma
            
            self.df_out.loc[:, f'dF/F0_thick_dendrite_{i+1}'] -= F0_thick_dend
            self.df_out[f'dF/F0_thick_dendrite_{i+1}'] /= F0_thick_dend
            
            self.df_out.loc[:, f'dF/F0_thin_dendrite_{i+1}'] -= F0_thin_dend
            self.df_out[f'dF/F0_thin_dendrite_{i+1}'] /= F0_thin_dend
            
            
            _df_out = self.df_out.loc[:,f'dF/F0_soma_{i+1}': f'dF/F0_thin_dendrite_{i+1}']
            _df_out.plot()
            
        

        """
        最大値と　Half decay time
        """
        self.half_decay_time = []
        sr_max = self.df_out.max()
        self.Max = sr_max.values.tolist()
        sr_max.name = 'max dF/F0'
        

        for c in self.col_out:
        
            max_index = self.df_out[self.df_out[c] == sr_max[c]].index
            MaxInd = max_index[0]#最大値をとるときのframeをindexとして取得
            half_max = sr_max[c]/2
            _sr = self.df_out.loc[MaxInd:, c]#ピークから最後までのデータを格納  
            half_max_index = (_sr - half_max).abs().idxmin()
            
            if (_sr - half_max).abs().min() <= 5.0:           
                self.half_decay_time.append((half_max_index-MaxInd)/self.frame_rate)
            else:
                self.half_decay_time.append('Dead')
                
           
        
        HalfDecayTime = pd.Series(data=self.half_decay_time, index=self.col_out) 
        HalfDecayTime.name = 'Half Decay Time(s)'
       
        
        """
        結果をまとめて出力する
        """
    def output(self):
    
        self.df_out2 = pd.DataFrame(data=[self.half_decay_time, self.Max],
                               index=['Half Decay Time(s)','max dF/F0'],                             
                               columns=self.col_out)
       
        for c in self.col_out:
           if self.df_out2.loc['max dF/F0', c] >=100   :              
               self.df_out.loc[:,c] = None
         
               self.df_out2.loc[:, c] = None
               
 #         elif self.df_out2.loc['Half Decay Time(s)', c] == 'Dead':
 #            self.df_out.loc[:,c] = None
 #            self.df_out2.loc[:, c] = None
              
                            
        self.df_out.plot() 
       
        
       
       
       
        self._df_out = pd.concat([self.df_out2, self.df_out])   
        self._df_out.columns = self.col_fin
       
        """
        for i in range (1, 3+1):
            for j in range (1, self.num_of_cells+1):
               
                num = i+3*(j-1)-1
                ind = self.col_fin[num]
                _df = self._df_out.iloc[:, num]
                _df = _df.rename(ind)
                self.df_fin = pd.concat([self.df_fin, _df], axis=1, sort=False)
        """
                
               
                
            
            
       
        
        
        

        '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''    
        if platform.system() == 'Windows':
   
            file_path_out = f'E:\FieldStimulation\FS_GCaMP\ResultsProcessed\{self.out_data}'
        elif platform.system() == 'Darwin':
            file_path_out = fr'/Volumes/My Passport/FieldStimulation/FS_GCaMP/ReslutsProcessed/{self.out_data}'
            
        with pd.ExcelWriter(file_path_out) as writer:
            self.df_fin.to_excel(writer, sheet_name=f'Sheet{self.sheet_num}')
       
        '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
        
            
    
        
        
        
            
    
            
            
            
            