# -*- coding: utf-8 -*-
"""
Created on Fri Dec  8 17:27:56 2023

@author: Shinya-XPS310
"""


import GCaMP_AnalysisProgram as ga
import tkinter as tk
from tkinter import ttk
# =============================================================================
# 関数の定義
# =============================================================================
def read_file(file_name):
    data = ga.GCaMP_Analyze(file_name.get())
    return data
    
def show_F(data):
    data.showF(sheet_num.get())
    
def show_dFF0(data, F0st, F0end):
    data.dff0(F0st.get(), F0end.get())
    
def output(data):
    data.output()
# =============================================================================
# 定義セクション
# =============================================================================

root = tk.Tk()
root.geometry('300x300')
root.title('Analysis Interface')

frame = tk.Frame(root)

lbl1 = tk.Label(text='File Name')
file_name = tk.Entry(width=30)
lbl2 = tk.Label(text='Number of Sheet')
sheet_num = tk.Entry(width=10)
lbl3 = tk.Label(text='F0 start')
F0st = tk.Entry(width=10)
lbl4 = tk.Label(text='F0 end')
F0end = tk.Entry(width=10)
button1 = tk.Button(frame, width=10, text='read_file', command=lambda:read_file(file_name))
button2 = tk.Button(frame, width=10, text='show F', command=lambda:show_F())
button3 = tk.Button(frame, width=10, text='show_dFF0', command=lambda:show_dFF0(data))
button4 = tk.Button(frame, width=10, text='output', command=lambda:output(data))

# =============================================================================
# 配置セクション
# =============================================================================

lbl1.grid(row=0,column=0)
file_name.grid(row=0,column=1)
lbl2.grid(row=1,column=0)
sheet_num.grid(row=2,column=1)
lbl3.grid(row=3,column=0)
F0st.grid(row=3,column=1)
lbl4.grid(row=4,column=0)
F0end.grid(row=4,column=1)
button1.grid(row=5,column=1)
button2.grid(row=6,column=1)
button3.grid(row=7,column=1)
button4.grid(row=8,column=1)


root.mainloop()



