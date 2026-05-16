import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.stats import skew

class EngineeringDataPipeline:
    def __init__(self, input_path, output_dir):
        self.input_path = input_path
        self.output_dir = output_dir
        self.raw_data = None
        self.cleaned_data = None
        self.metrics = {}
        
        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)

    # 1. UNIVERSAL FILE INGESTION MODULE (BYTE-LEVEL HEX SIGNATURE DETECTION)
    def ingest_data(self):
        print("[INFO] Analyzing dataset file signature...")
        try:
            if not os.path.exists(self.input_path):
                raise FileNotFoundError(f"Target file missing at {self.input_path}")
            
            with open(self.input_path, 'rb') as f:
                file_signature = f.read(4)
            
            print(f"[DEBUG] Raw File Hex Header Signature: {file_signature}")

            if file_signature.startswith(b'PK\x03\x04'):
                print("[DETECTION] File is verified as a Modern Compressed OpenXML Spreadsheet (.xlsx)")
                self.raw_data = pd.read_excel(self.input_path, engine='openpyxl')
            elif file_signature.startswith(b'\xd0\xcf\x11\xe0'):
                print("[DETECTION] File is verified as a Legacy Binary Spreadsheet (.xls)")
                self.raw_data = pd.read_excel(self.input_path, engine='xlrd')
            else:
                print("[DETECTION] File appears to be plain-text. Parsing via standard CSV reader engines...")
                encodings = ['utf-8', 'latin-1', 'cp1252']
                for enc in encodings:
                    try:
                        self.raw_data = pd.read_csv(self.input_path, encoding=enc)
                        print(f"[SUCCESS] Loaded text records using alternative '{enc}' encoding.")
                        return
                    except UnicodeDecodeError:
                        continue
                raise ValueError("Plain-text decoding sweeps exhausted. Data file structure corrupted.")

            print(f"[SUCCESS] Ingestion engine loaded {self.raw_data.shape[0]} structural elements.")
            
        except Exception as e:
            print(f"[FATAL ERROR] Automated File Reader Failed: {str(e)}")
            raise

    # 2. DATA CLEANING & UNIQUE FILTERING MODULE
    def clean_and_filter_data(self):
        print("[INFO] Beginning automated data cleaning pipeline...")
        try:
            if self.raw_data is None:
                raise ValueError("No dataframe matrix structures loaded to process.")
            
            self.raw_data.columns = self.raw_data.columns.astype(str).str.strip()
            df = self.raw_data.drop_duplicates()
            
            matched_age = [c for c in df.columns if 'age' in c.lower()]
            if matched_age:
                filter_col = matched_age[0]
                df[filter_col] = pd.to_numeric(df[filter_col], errors='coerce')
                df = df[df[filter_col] == 28]
                print(f"[FILTER APPLIED] Extracted data window matching logic parameters: {filter_col} == 28 days")
            else:
                df = df.iloc[:5000]
                print("[WARNING] Analytical filter criteria key not identified. Applying backup slicing matrix.")

            df = df.ffill().bfill()
            
            potential_x = [c for c in df.columns if 'cement' in c.lower()]
            potential_y = [c for c in df.columns if 'strength' in c.lower()]
            
            x_col = potential_x[0] if potential_x else df.columns[0]
            y_col = potential_y[0] if potential_y else df.columns[-1]
            self.target_cols = [x_col, y_col]
            
            print(f"[TARGETS SELECTED] Parameter X: '{x_col}' | Parameter Y: '{y_col}'")
            
            for col in self.target_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
            self.cleaned_data = df.dropna()
            
            cleaned_path = os.path.join(os.path.dirname(self.input_path), "dataset_cleaned.csv")
            self.cleaned_data.to_csv(cleaned_path, index=False)
            print(f"[SUCCESS] Intermediate telemetry stream cached to: {cleaned_path}")
            
        except Exception as e:
            print(f"[ERROR] Process sequence cleanup failed: {str(e)}")
            raise

    # 3. ENGINEERING DATA ANALYTICS MODULE
    def perform_analytics(self):
        print("[INFO] Executing mathematical analysis framework...")
        try:
            x_arr = self.cleaned_data[self.target_cols[0]].to_numpy()
            y_arr = self.cleaned_data[self.target_cols[1]].to_numpy()
            
            self.metrics[self.target_cols[0]] = {
                "Mean": np.mean(x_arr), "Median": np.median(x_arr),
                "Std_Dev": np.std(x_arr), "Variance": np.var(x_arr),
                "Skewness": skew(x_arr)
            }
            self.metrics[self.target_cols[1]] = {
                "Mean": np.mean(y_arr), "Median": np.median(y_arr),
                "Std_Dev": np.std(y_arr), "Variance": np.var(y_arr),
                "Skewness": skew(y_arr)
            }
            
            correlation_matrix = np.corrcoef(x_arr, y_arr)
            self.metrics["Correlation_R"] = correlation_matrix[0, 1]
            
            for var, stats in self.metrics.items():
                if isinstance(stats, dict):
                    print(f"\n--- Metrics for Structural Variable: {var} ---")
                    for k, v in stats.items():
                        print(f"  {k}: {v:.4f}")
            print(f"\n[CORRELATION COEFFICIENT]: {self.metrics['Correlation_R']:.4f}")
            
        except Exception as e:
            print(f"[ERROR] Structural statistics resolution error: {str(e)}")

    # 4. DATA VISUALIZATION MODULE (STATIC GRAPHICS - MINIMUM 3)
    def generate_static_plots(self):
        print("[INFO] Rendering publication static visualizations...")
        try:
            # Graph 1: Scatter Plot
            plt.figure(figsize=(6, 4))
            plt.scatter(self.cleaned_data[self.target_cols[0]], self.cleaned_data[self.target_cols[1]], alpha=0.6, color='#1f77b4')
            plt.title(f"{self.target_cols[0]} vs {self.target_cols[1]}")
            plt.xlabel(self.target_cols[0])
            plt.ylabel(self.target_cols[1])
            plt.grid(True, linestyle='--')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, "static_scatter.png"), dpi=300)
            plt.close()

            # Graph 2: Boxplot
            plt.figure(figsize=(6, 4))
            plt.boxplot([self.cleaned_data[self.target_cols[0]], self.cleaned_data[self.target_cols[1]]], labels=self.target_cols)
            plt.title("Structural Variable Distribution Profiles")
            plt.grid(axis='y', linestyle='--')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, "static_boxplot.png"), dpi=300)
            plt.close()

            # Graph 3: Correlation Heatmap Matrix
            plt.figure(figsize=(5, 4))
            corr_val = self.metrics.get("Correlation_R", 0)
            if np.isnan(corr_val): corr_val = 0.0
            heatmap_data = np.array([[1.0, corr_val], [corr_val, 1.0]])
            plt.imshow(heatmap_data, cmap='coolwarm', vmin=-1, vmax=1)
            plt.colorbar()
            plt.xticks(ticks=[0, 1], labels=self.target_cols)
            plt.yticks(ticks=[0, 1], labels=self.target_cols)
            for (i, j), val in np.ndenumerate(heatmap_data):
                plt.text(j, i, f"{val:.2f}", ha='center', va='center', color='black', weight='bold')
            plt.title("System Correlation Heatmap Matrix")
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, "static_heatmap.png"), dpi=300)
            plt.close()
            print("[SUCCESS] Static graphical charts rendered.")
        except Exception as e:
            print(f"[ERROR] Visualization Module Interrupted: {str(e)}")

    # 5. ANIMATED GRAPHICS MODULE (2 SEPARATE ANIMATIONS SHOWN SEPARATELY)
    def generate_animations(self):
        slice_df = self.cleaned_data.iloc[:100].reset_index(drop=True)
        if slice_df.empty: 
            print("[WARNING] Cleaned dataset is empty. Skipping animations.")
            return
            
        x_data = slice_df[self.target_cols[0]].to_numpy()
        y_data = slice_df[self.target_cols[1]].to_numpy()

        # --- ANIMATION 1: DYNAMIC PIPELINE FEED TRACE ---
        print("[INFO] Compiling Animation 1: Time-Series Feed Trace...")
        try:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            line, = ax1.plot([], [], 'o-', color='crimson', lw=1.5, markersize=4)
            ax1.set_xlim(np.min(x_data), np.max(x_data))
            ax1.set_ylim(np.min(y_data), np.max(y_data))
            ax1.set_title("Animation 1: Dynamic Data Pipeline Feed Trace")
            ax1.set_xlabel(self.target_cols[0])
            ax1.set_ylabel(self.target_cols[1])
            ax1.grid(True)

            def init_trace():
                line.set_data([], [])
                return line,

            def update_trace(frame):
                line.set_data(x_data[:frame], y_data[:frame])
                return line,

            ani1 = animation.FuncAnimation(fig1, update_trace, frames=len(slice_df), init_func=init_trace, blit=True, interval=80)
            ani1.save(os.path.join(self.output_dir, "dynamic_pipeline_feed.gif"), writer='pillow')
            plt.close(fig1) # Explicitly clear fig1 from memory state
            print("[SUCCESS] Animation 1 saved as dynamic_pipeline_feed.gif")
        except Exception as e:
            print(f"[ERROR] Animation 1 failed: {str(e)}")

        # --- ANIMATION 2: DYNAMIC DISTRIBUTION SHIFT (HISTOGRAM) ---
        print("[INFO] Compiling Animation 2: Structural Variance Distribution Shift...")
        try:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            y_full = self.cleaned_data[self.target_cols[1]].to_numpy()
            bins = np.linspace(np.min(y_full), np.max(y_full), 15)

            def update_hist(frame):
                ax2.clear()
                current_sample_size = min(15 + frame * 4, len(self.cleaned_data))
                data_slice = self.cleaned_data[self.target_cols[1]].iloc[:current_sample_size]
                
                ax2.hist(data_slice, bins=bins, color='darkred', edgecolor='black', alpha=0.7)
                ax2.set_title(f"Animation 2: Distribution Profile Shift (N={current_sample_size})")
                ax2.set_xlabel(self.target_cols[1])
                ax2.set_ylabel("Frequency Response Count")
                ax2.grid(True, linestyle=':', alpha=0.6)

            ani2 = animation.FuncAnimation(fig2, update_hist, frames=30, repeat=False)
            ani2.save(os.path.join(self.output_dir, "dynamic_distribution_shift.gif"), writer='pillow')
            plt.close(fig2) # Explicitly clear fig2 from memory state
            print("[SUCCESS] Animation 2 saved as dynamic_distribution_shift.gif")
        except Exception as e:
            print(f"[ERROR] Animation 2 failed: {str(e)}")

if __name__ == "__main__":
    pipeline = EngineeringDataPipeline(
        input_path=os.path.join("data", "dataset_original.csv"),
        output_dir="outputs"
    )
    pipeline.ingest_data()
    pipeline.clean_and_filter_data()
    pipeline.perform_analytics()
    pipeline.generate_static_plots()
    pipeline.generate_animations()
    print("\n[PROCESS COMPLETE] Your separate animations have been saved successfully!")