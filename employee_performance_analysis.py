import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


def main():
    # Q.1(a): Load the data, find missing values, and show them in a chart
    df = pd.read_csv("employee_performance.csv")
    print(df.isnull().sum())
    sns.heatmap(df.isnull(), cbar=False)
    plt.title("Missing values (yellow = blank)")
    plt.show()

    # Q.1(b): Find and remove duplicate rows
    print("Duplicate rows:", df.duplicated().sum())
    df = df.drop_duplicates()
    print("Rows now:", len(df))

    # Q.1(c): Replace the blank cells
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Experience_Years"] = df["Experience_Years"].fillna(df["Experience_Years"].median())
    df["Training_Score"] = df["Training_Score"].fillna(df["Training_Score"].median())
    df["Job_Satisfaction"] = df["Job_Satisfaction"].fillna(df["Job_Satisfaction"].median())
    df["Projects_Completed"] = df["Projects_Completed"].fillna(df["Projects_Completed"].median())
    df["Hours_Worked_Per_Week"] = df["Hours_Worked_Per_Week"].fillna(
        df["Hours_Worked_Per_Week"].mean()
    )
    df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
    df["Department"] = df["Department"].fillna(df["Department"].mode()[0])
    print("Blanks left:", df.isnull().sum().sum())

    # Q.1(d): Split the data into 80% training and 20% testing
    inputs = df.drop(["Employee_ID", "Performance"], axis=1)
    inputs = pd.get_dummies(inputs)
    answer = df["Performance"]
    X_train, X_test, y_train, y_test = train_test_split(
        inputs, answer, test_size=0.2, random_state=42
    )
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    # Q.2(a): Correlation between experience, training score, and performance
    df["Performance_Number"] = df["Performance"].map(
        {"Poor": 0, "Average": 1, "Good": 2}
    )
    table = df[["Experience_Years", "Training_Score", "Performance_Number"]].corr()
    print(table.round(2))
    sns.heatmap(table, annot=True, cmap="coolwarm")
    plt.title("Correlation: experience, training, performance")
    plt.show()

    # Q.2(b): Bar chart of performance by department
    counts = pd.crosstab(df["Department"], df["Performance"])
    print(counts)
    counts.plot(kind="bar")
    plt.title("Performance by department")
    plt.ylabel("Number of employees")
    plt.show()

    # Q.2(c): Find outliers, remove them, and draw a box plot
    for col in ["Experience_Years", "Training_Score"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        outliers = df[(df[col] < low) | (df[col] > high)]
        print(col, "| limits:", low, "to", high, "| outliers:", len(outliers))
        df = df[(df[col] >= low) & (df[col] <= high)]
        print("Rows after removing:", len(df))
    sns.boxplot(y=df["Training_Score"])
    plt.title("Training score after removing outliers")
    plt.show()

    # Q.2(d): Performance vs department comparison
    percent = pd.crosstab(df["Department"], df["Performance"], normalize="index") * 100
    print(percent.round(1))
    percent.plot(kind="bar", stacked=True)
    plt.title("Performance share within each department (%)")
    plt.show()

    # Q.2(e): Pie chart of high vs low performers
    high = (df["Performance"] == "Good").sum()
    low = len(df) - high
    print("High performers (Good):", high)
    print("Low performers (Average + Poor):", low)
    plt.pie(
        [high, low],
        labels=["High (Good)", "Low (Average + Poor)"],
        autopct="%1.1f%%",
    )
    plt.title("High vs low performers")
    plt.show()

    # Q.3: Predict Performance with a classifier and measure accuracy
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    accuracy = accuracy_score(y_test, predicted) * 100
    print("Accuracy:", round(accuracy, 2), "%")
    labels = ["Poor", "Average", "Good"]
    comparison = pd.DataFrame(
        {
            "Actual": pd.Series(y_test.values).value_counts().reindex(labels),
            "Predicted": pd.Series(predicted).value_counts().reindex(labels),
        }
    )
    print(comparison)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    comparison.plot(kind="bar", ax=ax[0])
    ax[0].set_title("Actual vs predicted counts")
    sns.heatmap(
        confusion_matrix(y_test, predicted, labels=labels),
        annot=True,
        fmt="d",
        xticklabels=labels,
        yticklabels=labels,
        cmap="Blues",
        ax=ax[1],
    )
    ax[1].set_title("Confusion matrix")
    plt.show()


if __name__ == "__main__":
    main()
