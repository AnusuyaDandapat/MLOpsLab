
pipeline {
    agent {
        label 'DC Agent 1'
    }

    stages {

        stage('Environment Check') {
            steps {
                echo 'Checking Python environment...'
                bat 'python --version'
            }
        }

        stage('Train ML Model') {
            steps {
                echo 'Starting Decision Tree Training...'
                bat 'python train.py'
            }
        }

        stage('Verify Model') {
            steps {
                echo 'Checking generated model and report...'
                bat 'if not exist models\\decision_tree.pkl exit /b 1'
                bat 'if not exist reports\\metrics.json exit /b 1'
                echo 'Model and report generated successfully!'
            }
        }
    }

    post {
        success {
            echo 'MLOps Pipeline Executed Successfully!'
        }

        failure {
            echo 'MLOps Pipeline Failed!'
        }
    }
}
