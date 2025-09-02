import pandas as pd
import pickle
import streamlit as st

with open("loan_default.pkl", "rb") as f:
    model = pickle.load(f)

st.title('Loan Application App')
st.write('Fill in the customer’s loan details')

# Input fields
longitude_gps = st.number_input('Longitude GPS', 3.43, 11.14, 3.73)
latitude_gps = st.number_input('Latitude GPS', 6.30, 10.29, 6.43)
delay_days = st.slider('Delay Days', 0.00, 30.00, 4.00)
loan_duration_days = st.number_input('Loan Duration Days', 5.00, 49.00, 7.00)
firstduedate = st.number_input('First Due Date', 706241.00, 736541.00, 720225.00)
creationdate = st.number_input('Creation Date', 702205.00, 736619.00, 712305.00)
approveddate = st.number_input('Approved Date', 700105.00, 737205.00, 701005.00)
closeddate = st.number_input('Closed Date', 701202.00, 737255.00, 705305.00)
firstrepaiddate = st.number_input('First Repaid Date', 703205.00, 738205.00, 724100.00)
bank_name_clients = st.selectbox('Bank Name Clients', ['Diamond Bank', 'First Bank', 'UBA'])
bank_account_type = st.selectbox('Bank Account Type', ['Other', 'Saving', 'Current'])
employment_status_clients = st.selectbox('Employment Status Clients', ['Unemployed', 'Permanent', 'Student'])
totaldue = st.number_input('Total Due', 30500.00, 65400.00, 34500.00)
loanamount = st.number_input('Loan Amount', 15000.00, 60000.00, 25000.00)
termdays = st.number_input('Term Days', 15.00, 90.00, 30.00)
due_month = st.number_input('Due Month', 1.00, 12.00, 4.00)
level_of_education_clients = st.selectbox('Level of Education Clients', ['Primary', 'Secondary', 'Tertiary'])

# Prediction button
if st.button('Predict the Loan Customer Information'):
    data = {
        'longitude_gps': [longitude_gps],
        'latitude_gps': [latitude_gps],
        'delay_days': [delay_days],
        'loan_duration_days': [loan_duration_days],
        'firstduedate': [firstduedate],
        'creationdate': [creationdate],
        'approveddate': [approveddate],
        'closeddate': [closeddate],
        'firstrepaiddate': [firstrepaiddate],
        'bank_name_clients': [bank_name_clients],
        'bank_account_type': [bank_account_type],
        'employment_status_clients': [employment_status_clients],
        'level_of_education_clients': [level_of_education_clients],
        'totaldue': [totaldue],
        'loanamount': [loanamount],
        'termdays': [termdays],
        'due_month': [due_month]
    }

    input_df = pd.DataFrame(data)

    # Predict
    prediction = model.predict(input_df)

    st.success(f'Loan predicted information is: {"Default" if prediction[0] == 1 else "Good Loan"}')


