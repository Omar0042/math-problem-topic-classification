import pandas as pd
from cleaner import clean_math_data
import sys


# preparing the data
# Default index is 0
ind = 0
# If arguments are provided and there's at least one argument
if len(sys.argv) > 1:
    try:
        ind = int(sys.argv[1])
    except ValueError:
        print(f"Invalid index: {sys.argv[1]}, using default index 0")

data = pd.read_csv("data/train.csv")
print("Before cleaning:================================================")
print(data['Question'][ind])
data['Question'] = clean_math_data(data['Question'])
print("After cleaning:================================================")

print(data['Question'][ind])

def topic_label_map(index):
    topics = {
        0: "Algebra",
        1: "Geometry and Trigonometry",
        2: "Calculus and Analysis",
        3: "Probability and Statistics",
        4: "Number Theory",
        5: "Combinatorics and Discrete Math",
        6: "Linear Algebra",
        7: "Abstract Algebra and Topology"
    }
    return topics.get(index, "Unknown Topic")

print(topic_label_map(data['label'][ind]))