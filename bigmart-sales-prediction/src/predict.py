"""
Big Mart Sales Prediction - Final Prediction Script

This script loads the trained model and generates predictions for the test dataset.
"""

import pandas as pd
import numpy as np
import pickle
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')


class BigMartPredictor:
    """
    A class to handle the complete prediction pipeline for Big Mart Sales
    """
    
    def __init__(self, model_path, encoders_path, features_path):
        """
        Initialize the predictor with trained model and preprocessing objects
        
        Args:
            model_path: Path to the saved model file
            encoders_path: Path to the saved label encoders
            features_path: Path to the saved feature names
        """
        self.model = self._load_pickle(model_path)
        self.label_encoders = self._load_pickle(encoders_path)
        self.feature_names = self._load_pickle(features_path)
        
    @staticmethod
    def _load_pickle(file_path):
        """Load pickle file"""
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    
    def apply_feature_engineering(self, data):
        """
        Apply the same feature engineering transformations as training
        
        Args:
            data: Raw test dataframe
            
        Returns:
            Transformed dataframe with engineered features
        """
        df = data.copy()
        
        print("Applying feature engineering...")
        
        # 1. Clean Item_Fat_Content
        df['Item_Fat_Content'] = df['Item_Fat_Content'].replace({
            'low fat': 'Low Fat',
            'LF': 'Low Fat',
            'reg': 'Regular'
        })
        
        # 2. Extract Item Category
        df['Item_Category'] = df['Item_Identifier'].apply(lambda x: x[:2])
        category_map = {
            'FD': 'Food',
            'DR': 'Drinks',
            'NC': 'Non-Consumable'
        }
        df['Item_Category_Name'] = df['Item_Category'].map(category_map)
        
        # 3. Adjust Fat Content for Non-Consumable items
        df.loc[df['Item_Category_Name'] == 'Non-Consumable', 'Item_Fat_Content'] = 'Non-Edible'
        
        # 4. Handle missing Item_Weight
        item_weight_avg = df.groupby('Item_Identifier')['Item_Weight'].mean()
        missing_mask = df['Item_Weight'].isnull()
        df.loc[missing_mask, 'Item_Weight'] = df.loc[missing_mask, 'Item_Identifier'].map(item_weight_avg)
        df['Item_Weight'].fillna(df['Item_Weight'].mean(), inplace=True)
        
        # 5. Handle zero visibility
        visibility_avg = df[df['Item_Visibility'] > 0].groupby('Item_Type')['Item_Visibility'].mean()
        zero_mask = df['Item_Visibility'] == 0
        df.loc[zero_mask, 'Item_Visibility'] = df.loc[zero_mask, 'Item_Type'].map(visibility_avg)
        
        # 6. Handle missing Outlet_Size
        df.loc[(df['Outlet_Size'].isnull()) & (df['Outlet_Type'] == 'Grocery Store'), 'Outlet_Size'] = 'Small'
        outlet_size_mode = df.groupby('Outlet_Type')['Outlet_Size'].apply(
            lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Medium'
        )
        missing_mask = df['Outlet_Size'].isnull()
        df.loc[missing_mask, 'Outlet_Size'] = df.loc[missing_mask, 'Outlet_Type'].map(outlet_size_mode)
        
        # 7. Create Outlet_Age
        df['Outlet_Age'] = 2013 - df['Outlet_Establishment_Year']
        
        # 8. Create Price_per_Unit_Weight
        df['Price_per_Unit_Weight'] = df['Item_MRP'] / df['Item_Weight']
        
        # 9. Create Item_MRP_Category
        df['Item_MRP_Category'] = pd.cut(df['Item_MRP'], 
                                          bins=[0, 69, 136, 203, 270],
                                          labels=['Low', 'Medium', 'High', 'Very High'])
        
        # 10. Create Visibility_Category
        df['Visibility_Category'] = pd.cut(df['Item_Visibility'], 
                                            bins=[0, 0.05, 0.10, 0.15, 1],
                                            labels=['Low', 'Medium', 'High', 'Very High'])
        
        # 11. Create Outlet_Location_Score
        location_map = {'Tier 3': 1, 'Tier 2': 2, 'Tier 1': 3}
        df['Outlet_Location_Score'] = df['Outlet_Location_Type'].map(location_map)
        
        print("Feature engineering complete!")
        return df
    
    def prepare_features(self, data):
        """
        Prepare features for prediction by selecting and encoding
        
        Args:
            data: Feature-engineered dataframe
            
        Returns:
            Processed feature matrix ready for prediction
        """
        df = data.copy()
        
        # Drop unnecessary columns
        features_to_drop = ['Item_Identifier', 'Outlet_Identifier',
                            'Item_Category', 'Item_MRP_Category', 'Visibility_Category',
                            'Outlet_Establishment_Year']
        
        # Keep only features that exist in the data
        features_to_drop = [f for f in features_to_drop if f in df.columns]
        
        X = df.drop(features_to_drop, axis=1)
        
        # Encode categorical variables using saved encoders
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        
        for col in categorical_cols:
            if col in self.label_encoders:
                le = self.label_encoders[col]
                # Handle unseen categories
                X[col] = X[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                X[col] = le.transform(X[col].astype(str))
            else:
                # If encoder not found, use label encoding on the fly
                X[col] = pd.factorize(X[col])[0]
        
        # Ensure column order matches training
        X = X[self.feature_names]
        
        return X
    
    def predict(self, test_data):
        """
        Generate predictions for test data
        
        Args:
            test_data: Raw test dataframe
            
        Returns:
            Array of predictions
        """
        # Apply feature engineering
        test_fe = self.apply_feature_engineering(test_data)
        
        # Prepare features
        X_test = self.prepare_features(test_fe)
        
        # Make predictions
        print("Generating predictions...")
        predictions = self.model.predict(X_test)
        
        # Ensure no negative predictions
        predictions = np.maximum(predictions, 0)
        
        print(f"Predictions generated! Shape: {predictions.shape}")
        return predictions
    
    def create_submission(self, test_data, predictions, output_path):
        """
        Create submission file in required format
        
        Args:
            test_data: Original test dataframe (for identifiers)
            predictions: Predicted sales values
            output_path: Path to save submission file
        """
        submission = pd.DataFrame({
            'Item_Identifier': test_data['Item_Identifier'],
            'Outlet_Identifier': test_data['Outlet_Identifier'],
            'Item_Outlet_Sales': predictions
        })
        
        submission.to_csv(output_path, index=False)
        print(f"\nSubmission file created: {output_path}")
        print(f"Submission shape: {submission.shape}")
        print(f"\nFirst few predictions:")
        print(submission.head(10))
        
        return submission


def main():
    """
    Main function to run the prediction pipeline
    """
    print("=" * 60)
    print("Big Mart Sales Prediction - Prediction Pipeline")
    print("=" * 60)
    
    # Define paths
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / 'data'
    models_dir = base_dir / 'models'
    output_dir = base_dir / 'output'
    
    # Input files
    test_file = data_dir / 'test_AbJTz2l.csv'
    model_file = models_dir / 'bigmart_sales_model.pkl'
    encoders_file = models_dir / 'label_encoders.pkl'
    features_file = models_dir / 'feature_names.pkl'
    
    # Output file
    submission_file = output_dir / 'submission.csv'
    
    # Check if files exist
    if not test_file.exists():
        print(f"\nError: Test file not found at {test_file}")
        print("Please place your test file in the data directory.")
        return
    
    if not model_file.exists():
        print(f"\nError: Model file not found at {model_file}")
        print("Please train the model first using the modeling notebook.")
        return
    
    # Load test data
    print(f"\nLoading test data from: {test_file}")
    test_data = pd.read_csv(test_file)
    print(f"Test data shape: {test_data.shape}")
    
    # Initialize predictor
    print("\nLoading trained model and preprocessors...")
    predictor = BigMartPredictor(model_file, encoders_file, features_file)
    
    # Generate predictions
    print("\nStarting prediction pipeline...")
    predictions = predictor.predict(test_data)
    
    # Create submission file
    submission = predictor.create_submission(test_data, predictions, submission_file)
    
    # Print statistics
    print("\n" + "=" * 60)
    print("PREDICTION STATISTICS")
    print("=" * 60)
    print(f"Mean predicted sales: {predictions.mean():.2f}")
    print(f"Median predicted sales: {np.median(predictions):.2f}")
    print(f"Min predicted sales: {predictions.min():.2f}")
    print(f"Max predicted sales: {predictions.max():.2f}")
    print(f"Std dev: {predictions.std():.2f}")
    
    print("\n" + "=" * 60)
    print("PREDICTION COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
