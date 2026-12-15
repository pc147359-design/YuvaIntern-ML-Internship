"""YuvaIntern Task 2: Hands-On Data Lab Implementation
Install: pip install pandas numpy matplotlib
Run: python task2_hands_on_data_lab.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = {
    "Student": ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Sara"],
    "Python": [78, 85, 90, 67, 72, 88],
    "Statistics": [74, 89, 92, 70, 68, 84],
    "Attendance": [90, 95, 98, 80, 75, 93]
}
df = pd.DataFrame(data)

print("\n--- Original Dataset ---")
print(df)
print("\n--- Summary Statistics ---")
print(df.describe())

df["Average"] = df[["Python", "Statistics"]].mean(axis=1)
df["Performance"] = np.where(df["Average"] >= 80, "Good", "Needs Improvement")

print("\n--- Processed Dataset ---")
print(df)
print("\n--- Students with Average >= 80 ---")
print(df[df["Average"] >= 80][["Student", "Average", "Performance"]])
print("\n--- Sorted by Average ---")
print(df.sort_values("Average", ascending=False)[["Student", "Average"]])

print("\nClass average:", round(df["Average"].mean(), 2))
print("Highest average:", df.loc[df["Average"].idxmax(), "Student"])
print("Lowest average:", df.loc[df["Average"].idxmin(), "Student"])

plt.figure(figsize=(8, 5))
plt.bar(df["Student"], df["Average"])
plt.title("Student Average Marks")
plt.xlabel("Student")
plt.ylabel("Average Marks")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("student_average_chart.png", dpi=150)

df.to_csv("processed_student_data.csv", index=False)
print("\nSaved student_average_chart.png and processed_student_data.csv")
