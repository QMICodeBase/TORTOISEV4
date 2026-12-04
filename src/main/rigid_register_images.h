#ifndef RIGIDREGISTERIMAGES_H
#define RIGIDREGISTERIMAGES_H


#include "TORTOISE.h"
#include "itkEulerPhaseScale3DTransform.h"


using QuadraticTransformType=TORTOISE::OkanQuadraticTransformType;
using CompositeTransformType=TORTOISE::CompositeTransformType;
using RigidTransformType= TORTOISE::RigidTransformType;

using RigidPhaseScaleTransformType = itk::EulerPhaseScale3DTransform<double>;


QuadraticTransformType::Pointer CompositeLinearToQuadratic(const CompositeTransformType * compositeTransform, std::string phase);
QuadraticTransformType::Pointer RigidRegisterImages(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,std::string metric_type="CC");
RigidTransformType::Pointer RigidRegisterImagesEuler(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,std::string metric_type="CC",float lr=0.4,bool gd=0, RigidTransformType::Pointer in_trans=nullptr,bool disable_MI_multithreading=0);
RigidTransformType::Pointer RigidRegisterImagesEulerSmall(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,std::string metric_type="CC");

RigidPhaseScaleTransformType::Pointer RigidScaleShearRegisterImages(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,int phase_dim , std::string metric_type="CC",float lr=0.4,RigidTransformType::Pointer in_trans=nullptr);



RigidTransformType::Pointer MultiStartRigidSearch(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,std::string metric_type);

RigidTransformType::Pointer  TranslationRegisterImages(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,std::string metric_type,bool onlyXZ=0);



#endif
