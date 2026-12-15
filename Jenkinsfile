@Library('MLOPS.P2-shared-library') _
pipeline {
    environment {
        PYTHONIOENCODING = 'utf-8'
    }
    agent any
    environment { ALERT_EMAIL = 'your-email@example.com' }
    stages {
        stage('Setup Environment') {
            steps { bat 'python -m pip install -r requirements.txt' }
        }
        stage('Dev Pipeline') {
            when { branch 'dev' }
            steps {
                script {
                    try { mlopsSteps.runPythonStage('pipeline.py', '--stage dev') }
                    catch (err) { mlopsSteps.notifyFailure('DEV', env.ALERT_EMAIL); error("Dev failed") }
                }
            }
        }
        stage('Pre-Prod Pipeline') {
            when { branch 'main' }
            steps {
                script {
                    try { mlopsSteps.runPythonStage('pipeline.py', '--stage preprod') }
                    catch (err) { mlopsSteps.notifyFailure('PRE-PROD', env.ALERT_EMAIL); error("Pre-Prod failed") }
                }
            }
        }
        stage('Prod Pipeline') {
            when { buildingTag() }
            steps { script { mlopsSteps.runPythonStage('pipeline.py', '--stage prod') } }
        }
    }
}
