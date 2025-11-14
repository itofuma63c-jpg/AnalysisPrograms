import analysisApp as analysis
import tkinter as tk

root = tk.Tk()
root.configure(bg='black')
app = analysis.ShowPlotApp(master=root)
root.mainloop()