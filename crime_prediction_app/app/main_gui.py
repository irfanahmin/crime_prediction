import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
from .preprocessing import preprocess
from .visualization import (
    plot_pie_categories, plot_hourly_trends,
    plot_monthly_trends, plot_top_locations,
    plot_forecasting, plot_comparison
)
from .utils import load_data

class CrimeApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Crime Data Analysis')
        self.geometry('900x700')
        # Main Frame - Green
        mf = tk.Frame(self, bg='darkgreen', height=300)
        mf.pack(fill='x')
        tk.Label(mf, text='MAIN FRAME', font=('Arial',18,'bold'), fg='white', bg='darkgreen').pack(pady=5)
        tk.Button(mf, text='Load Crime Dataset', command=self.load_dataset).pack(pady=5)
        self.ta = tk.Text(mf, height=10, width=100)
        self.ta.pack(pady=5)
        tk.Button(mf, text='Data Preprocessing', command=self.open_preprocessing).pack(pady=5)

    def load_dataset(self):
        f = filedialog.askopenfilename(filetypes=[('CSV','*.csv')])
        if not f: return
        try:
            self.raw_df = load_data(f)
            self.ta.delete(1.0, 'end')
            self.ta.insert('end', self.raw_df.head(20).to_string(index=False))
            messagebox.showinfo('Loaded','Raw dataset loaded!')
        except Exception as e:
            messagebox.showerror('Error', str(e))

    def open_preprocessing(self):
        if not hasattr(self, 'raw_df'):
            messagebox.showerror('Error','Load dataset first')
            return
        df = preprocess(None) if False else preprocess  # workaround namespace
        self.df = preprocess  # will be replaced
        # Actually preprocess
        self.df = preprocess(self.raw_df)
        # New window
        pw = tk.Toplevel(self)
        pw.title('Data Preprocessing')
        pf = tk.Frame(pw, bg='brown')
        pf.pack(fill='both', expand=True)
        tk.Label(pf, text='DATA PREPROCESSING', font=('Arial',18,'bold'), fg='white', bg='brown').pack(pady=5)
        txt = tk.Text(pf, height=10, width=100)
        txt.pack(pady=5)
        txt.insert('end', self.df.head(20).to_string(index=False))
        # Viz buttons
        btnf = tk.Frame(pf)
        btnf.pack(pady=10)
        tk.Button(btnf, text='Pie Chart', command=lambda: plot_pie_categories(self.df)).grid(row=0,column=0,padx=5)
        tk.Button(btnf, text='Hourly Trend', command=lambda: plot_hourly_trends(self.df, ['SAN FRANCISCO','CHICAGO','PHILADELPHIA'])).grid(row=0,column=1,padx=5)
        tk.Button(btnf, text='Monthly Trend', command=lambda: plot_monthly_trends(self.df, ['SAN FRANCISCO','CHICAGO','PHILADELPHIA'])).grid(row=0,column=2,padx=5)
        tk.Button(btnf, text='Top Locations', command=lambda: plot_top_locations(self.df, n=10)).grid(row=1,column=0,padx=5, pady=5)
        tk.Button(btnf, text='Forecast', command=lambda: plot_forecasting(self.df)).grid(row=1,column=1,padx=5)
        tk.Button(btnf, text='Compare', command=lambda: plot_comparison(self.df)).grid(row=1,column=2,padx=5)

if __name__=='__main__':
    app = CrimeApp()
    app.mainloop()


# python -m app.main_gui    