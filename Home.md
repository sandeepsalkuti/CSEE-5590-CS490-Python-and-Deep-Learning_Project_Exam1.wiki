                                                                 

                                                                   **Project – Exam1**

                                                     **CSEE 5590/CS490: Python and Deep Learning**

**Group 8:**

**Medavarapu Sumanth: 29**

**Roshna Toke: 50**

**Salkuti Sandeep Reddy: 41**

**Patchala Sai Chand: 34**

**Ramineni Pardha Saradhi: 38**

**Introduction:**

This project is about five different questions which we must solve using given methods and importing respective libraries and methods.
Objectives:

The objective of this project is it will cover all the concepts which we have learned in the class. To learn different algorithms and its advantages, disadvantages, and its accuracy. We can compare best algorithm which suits to our dataset.
Approaches/Methods & Workflow:

**1) It is important that credit card companies are able to recognize fraudulent credit card transactions so that customers are not charged for items that they did not purchase.**

**The link here is a dataset for fraud detection Link.**

**Description of the dataset**

**1)Time: Number of seconds elapsed between this transaction and the first transaction in the dataset**

**2)V1-V28: Result of a PCA Dimensionality reduction to protect user identities and sensitive features**

**a) Apply Any classification of your choice (KNN, Naïve Bayes, SVM, Random Forest, …) and report the performance**

It is important  that  credit  card  companies  are  able  to  recognize  fraudulent  credit  card transactions so that customers are not charged for items that they did not purchase.
->Here we have taken credit card dataset which contains time column , and v1-v28(which is in the form of PCA Dimensionality) as shown below.
 
->Here we have class column, which contains 1 or 0 value, If it is 1 ,then it is considered as fraud transaction otherwise normal 
->we are getting fraud and normal data separately by checking condition class=1 and 0 as shown below.
->then we are taking small fraction of dataset as it is too large and finding out the outlier fraction.
 

**b)Visualize the number of samples per class (This is a binary classification, 0: Non-Fraud and 1: Fraud) and report your observation.**

->In the below code, we have taken value counts and visualized how many fraud and normal transaction by using bar graph
 


**c)This dataset is unbalanced meaning we don’t have equal number of samples per class. Consequently, we need specific techniques when dealing with unbalanced dataset. Please study one of the techniques or challenges we face while working on unbalanced dataset and discuss it shortly.**

->In the above code ,we are taking independent and dependent features using iloc[:,-1] i.e, all rows and last column
 -> we are getting the outliers using random state, then we are 3 classifiers ,in that we are using isolation forest and local outlier factor as the data is unbalanced dataset.as these models are good at handling unbalanced dataset 
->Isolation forest model, which isolates the values by selecting a feature , and it selects a split value randomly between minimum and maximum values of that feature
->Local outlier factor:
1) if a cluster contains more than min no of objects ,it considers other objects as local outliers, when it is compared to this cluster
2)Also, if objects contains smaller than max number, then they are considered as local outliers
 
->In the above code, we are performing the training, predicting ,and checking the accuracy for 3 classifiers
->By seeing the below output, we can conclude that SVM model got less accuracy 0.76,and more errors 6687, whereas other models like isolation forest got just 73 errors ,and accuracy is more(0.99).
->isolation forest  is considered as best performance model compare to local outlier factor i.e,97 errors.

***

**Q.2  Apply K-means on the dataset in this link and visualize the clusters using matplotlib or seaborn.**

**Our goal is to cluster our customers into buying groups based off of their Annual Income and Spending Scores**

**Report which K is the best using the elbow method.**

**Evaluate with silhouette score or other scores relevant for unsupervised approaches (before applying clustering clean the data set if needed)**

**Can you interpret the clustering result that you have visualized?**

**Approaches:**

1)	Imported required libraries and loaded given dataset.
2)	Dropped ‘CustomerId’ column.
3)	Checked for Null Values for data cleaning.
4)	Showing grouping of customers based on Spending score and Annual income by using seaborn barplot.
5)	Written one function for mapping gender value. (M=0, F=1)
6)	Performed K-Means Clustering using Elbow method. K = 5.
7)	Scaled the data and calculated silhouette score.
8)	From box plot visualization, we can interpret that range of spending score is more than annual income.
9)	Shown interpretation based on three parameters. (Age, Annual Income, Spending score)

***

**3)Use the dataset in this link. Predict the temperature using the weather details specified in the columns**

**Description of the dataset:**

**This dataset has 12 columns and we want to predict “Temperature (C)” using other independent variables.**

**a) Apply some Exploratory Data Analysis to draw some insight from the data**

**b) Visualize the data and draw the model line**

**c) Evaluate the model and try to interpret the performance that you get**

**Solution:**

a) In this task initially loaded all required libraries and read dataset. Checked for any null values in the dataset as we found nulls in  ‘Precip Type’  column replaces null value with rain value and loaded dependent and independent values into X and y. Then splitted complete dataset into training and testing data and performed analysis on the dataset. Used linear regression, Polynomial regression and Random forest regression to check for error rates. Randomforest yields much less error rate so applied that model. Below are screenshots of working code along with output images.
 ![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task3/screenshots/1.JPG)

![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task3/screenshots/2.JPG)

![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task3/screenshots/3.JPG)

![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task3/screenshots/4.JPG)

![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task3/screenshots/5.JPG)

![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task3/screenshots/6.JPG)

b& c)
Below is the accuracy score for both test and training data as it yields better accuracy score by applying randomforest.
 
 ![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task3/screenshots/7.JPG)

![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task3/screenshots/8.JPG)

![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task3/screenshots/9.JPG)

![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task3/screenshots/10.JPG)
 
 

***

**4)Use the dataset in this link and apply classification on that.**

**Description of the dataset:**

**The dataset is Spam Dataset and has two columns**

**1) class**
**2) text**

**You need to initially clean the text data and apply the techniques we have learned for transforming the text data into numeric format (TFIDF, Count_Vectorizer, …)**

**Evaluate the model and try to interpret the result**

**Solution:**
Importing basic required libraries from nltk and sklearn and we can see our data has ham which means not spam and spam data . Reading data set initially. 
Importing ‘re’ for use of regular expression and importing nltk for use of stopwords, stemming etc. Importing porter stemmer which helps us to find base root form of word and initializing the variable of porter stemmer and creating empty list where after all data processing we can append to this. Running a for loop through all messages and removing all extra letters or symbols except a-z and A-Z  and replacing with space after removal and at last lowering them to small letters and  splitting each word so it would be helpful for stemming. Checking for each word whether it is present in stop words if it doesn’t exist then it performs stemming on the word and joining them to sentence and appending to list.

![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task4/screenshot/1.JPG)

 
Next creating bag of words or document matrix using CountVectorizer and object is called with max_features to select frequent words and performing fit_transform on this and converting it to array. As Class column is two categorical data using dummies converting to numerical data upon existence with value 1 and non-existence with value 0.  Using tain_test_split splitting data to training data and testing data then using NaïveBayes classification technique as it yields better results for nltk problems and fitting with train data and predicting using test data. At printing confusion matrix and accuracy scores. 
 
![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task4/screenshot/2.JPG)


Below is screenshot of code and output samples with accuracy score of model and confusion matrix.
 
![](https://github.com/sandeepsalkuti/CSEE-5590-CS490-Python-and-Deep-Learning_Project_Exam1/blob/master/task4/screenshot/3.JPG)



**Q.5 Pick any dataset online for the classification problem which includes both numeric and non-numeric features**

**1)Perform exploratory data analysis on the data set (it can be anything on your choice that gives insight about the dataset)**

**2)Apply the three classification algorithms Naïve Bayes, SVM and KNN on the chosen data set and report which classifier gives better result.**

**3)Try SVM with linear and non-linear kernel and report which one gives better performance**

**Approaches:**

1)	We used data from link: https://www.kaggle.com/wenruliu/adult-income-dataset  to predict whether income exceeds $50K per year.
2)	Importing required libraries.
3)	Extracting required training data and target column (income).
4)	We checked whether null values are present or not, but we didn’t find any null value.
5)	Also, we are removing NAN values by using ‘dropna’ method by using ‘axis=0’(row).
6)	We are using Encoding categorical features.
7)	Used train_test_split for splitting data into respective test, train variables.
8)	Trained the model using given algorithms (GNB, SVM and, KNN) and calculated its accuracy.
9)	Predicted best accuracy algorithm. (SVM=1)
10)	 Checked the performance of Linear and Non-Linear SVM Kernel and plotted on bar graph.

Workflow:

 

 

 

 

 

Output:

 
 

 





***

**Datasets:**
The Dataset we used in this project was: 
1. https://umkc.app.box.com/s/6cnan5zesgntmsxzlgbjwjoiii6fywmj
2. https://umkc.app.box.com/s/lwr3s70prbe3tdifzx6fblq7wqln54xq
3.  https://umkc.app.box.com/s/de9bdscv3ys9ff1sjogbfzppzy1o477a
4. https://umkc.app.box.com/s/mlmyznn0667tbgui5urnzbos1i1c48qf
5. https://www.kaggle.com/wenruliu/adult-income-dataset

**Parameters:**

In this project we have used multiple parameters in all questions like,
n_clusters, init, df.iloc, X_train, X_test, y_train, y_test, n_neighbors, kernel, color, axis, inplace, style, color_codes, ascending, linewidth, marker, figsize etc. 

**Evaluation & Discussion:**

Evaluation of all the questions are shown in Workflow feature.
All the team members have discussed on all the dataset that we used, solving questions and its evaluation.

**Conclusion:**

We learned how to apply machine learning concepts and algorithms to capture required data from dataset and predict the respective output. By solving all the questions, we got enough knowledge of Python and Deep Learning.
                                               