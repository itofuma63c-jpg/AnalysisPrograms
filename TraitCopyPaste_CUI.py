# -*- coding: utf-8 -*-
"""
Created on Sat Jan  6 19:29:47 2024

@author: Shinya-XPS310
"""


import copy_paste as cp

d = cp.TraitCopyPaste('231206_GCaMP_02_60Hz')

cell_number = 1


d.TraitOutput(cell_number, 'h')
result_h = d.df_result


d.TraitOutput(cell_number, 'm')
result_m = d.df_result