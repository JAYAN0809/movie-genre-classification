import pickle

# load trained model
model = pickle.load(open("model/genre_model.pkl", "rb"))

# load saved vectorizer
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

plot = input("Enter movie plot: ")

# convert text to features
X = vectorizer.transform([plot])

prediction = model.predict(X)

print("Predicted Genre:", prediction[0])