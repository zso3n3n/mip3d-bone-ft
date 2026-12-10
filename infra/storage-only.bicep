targetScope = 'subscription'

@description('Resource group that owns the Storage account.')
param resourceGroupName string = 'zs-medical-ray-demo'

@description('Azure region for the resource group and Storage account.')
@allowed([
  'southafricanorth'
])
param location string = 'southafricanorth'

@description('Short token used in the Storage account name.')
@minLength(3)
@maxLength(12)
param namePrefix string = 'mip3d'

@description('Tags applied to the resource group and Storage account.')
param tags object = {
  workload: 'mip3d-bone-ft'
  environment: 'dev'
  managedBy: 'bicep'
}

var uniqueSuffix = uniqueString(subscriptionResourceId('Microsoft.Resources/resourceGroups', resourceGroupName))
var safePrefix = toLower(namePrefix)
var storageAccountName = take('${safePrefix}${uniqueSuffix}st', 24)
var containerNames = [
  'raw'
  'prepared'
  'models'
  'checkpoints'
  'runs'
]

resource targetResourceGroup 'Microsoft.Resources/resourceGroups@2024-11-01' = {
  name: resourceGroupName
  location: location
  tags: tags
}

module storage 'modules/storage-only.bicep' = {
  name: 'deploy-${namePrefix}-storage'
  scope: targetResourceGroup
  params: {
    location: location
    storageAccountName: storageAccountName
    containerNames: containerNames
    tags: tags
  }
}

output resourceGroupName string = targetResourceGroup.name
output storageAccountName string = storage.outputs.storageAccountName
output storageAccountId string = storage.outputs.storageAccountId
output storageContainers string[] = containerNames
