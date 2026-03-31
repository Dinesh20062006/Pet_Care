import pandas as pd
import random
import os

animals_breeds = {
    'Dogs': ['Labrador', 'German Shepherd', 'Golden Retriever', 'Pug', 'Beagle', 'Bulldog', 'Husky', 'Rottweiler', 'Doberman', 'Dachshund'],
    'Cats': ['Persian', 'Siamese', 'Bengal', 'Ragdoll', 'Maine Coon', 'Sphynx', 'British Shorthair', 'Abyssinian', 'Scottish Fold', 'Russian Blue'],
    'Squirrel': ['Indian Palm Squirrel', 'Grey Squirrel', 'Red Squirrel', 'Flying Squirrel', 'Fox Squirrel', 'Ground Squirrel', 'Tree Squirrel', 'Malabar Giant Squirrel', 'Chipmunk', 'Striped Squirrel'],
    'Rabbit': ['Angora', 'Lionhead', 'Dutch', 'Flemish Giant', 'Mini Lop', 'Rex', 'Himalayan', 'New Zealand', 'Californian', 'Satin'],
    'Cow': ['Jersey', 'Holstein', 'Gir', 'Sahiwal', 'Red Sindhi', 'Ongole', 'Brown Swiss', 'Tharparkar', 'Kangayam', 'Hallikar'],
    'Parrot': ['African Grey', 'Macaw', 'Cockatiel', 'Budgerigar', 'Lovebird', 'Amazon Parrot', 'Eclectus', 'Conure', 'Lorikeet', 'Parakeet'],
    'Goat': ['Boer', 'Saanen', 'Jamunapari', 'Black Bengal', 'Alpine', 'Toggenburg', 'Osmanabadi', 'Malabari', 'Kiko', 'Barbari'],
    'Hen': ['Leghorn', 'Rhode Island Red', 'Plymouth Rock', 'Sussex', 'Kadaknath', 'Aseel', 'Brahma', 'Cochin', 'Cornish', 'Australorp'],
    'Pigeon': ['Rock Pigeon', 'Fantail', 'King Pigeon', 'Homing Pigeon', 'Tumbler', 'Jacobin', 'Lahore', 'Modena', 'Roller', 'Frillback'],
    'Fish': ['Goldfish', 'Betta', 'Guppy', 'Angelfish', 'Molly', 'Tetra', 'Koi', 'Catfish', 'Oscar', 'Zebra Fish']
}

pastels = ['A2D2FF', 'FFC8DD', 'FFAFCC', 'BDE0FE', 'CDB4DB', 'FFDFD3', 'F4F1DE', 'D4A373', 'E9EDC9', 'CCD5AE']

data = []

activities = ['Low', 'Moderate', 'High']
foods = ['Dry Kibble', 'Wet Food', 'Seeds', 'Hay', 'Grass', 'Insects', 'Pellets', 'Corn']
risks = ['Low', 'Medium', 'High']

# Generate basic data, then to make the ML model learn something sensible, 
# let's map older age + low activity to higher risk, etc. for some variation
for animal, breeds in animals_breeds.items():
    for breed in breeds:
        short_name = breed.replace(' ', '+')
        color = random.choice(pastels)
        image_url = f"https://placehold.co/400x300/{color}/333333?text={short_name}"
        desc = f"The {breed} is a popular type of {animal.lower()}. Known for its unique characteristics."
        
        # we generate 5 samples per breed to have a slightly larger dataset for ML
        for _ in range(5):
            age = random.randint(1, 15)
            activity = random.choice(activities)
            food = random.choice(foods)
            
            # Simple heuristic risk
            risk_score = 0
            if age > 10: risk_score += 1
            if activity == 'Low': risk_score += 1
            if food in ['Insects', 'Corn']: risk_score += 1
            
            if risk_score >= 2:
                risk = 'High'
            elif risk_score == 1:
                risk = 'Medium'
            else:
                risk = 'Low'
                
            data.append([animal.lower(), breed, image_url, desc, age, activity, food, risk])

df = pd.DataFrame(data, columns=['animal', 'breed', 'image', 'description', 'age', 'activity', 'food', 'risk'])

if not os.path.exists('data'):
    os.makedirs('data')

df.to_csv('data/dataset.csv', index=False)
print("dataset.csv created successfully with", len(df), "rows.")
